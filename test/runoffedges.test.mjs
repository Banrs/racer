import { test } from 'node:test';
import assert from 'node:assert/strict';
import { runoffMap, SURF } from '../src/world/track/track.js';

// The run-off map stores bands per survey row (1 m) in cells of 0.25 m. A boundary that drifts slowly across the cells
// (a straight painted edge a few centimetres off the white line's parallel) used to come out as a staircase of 0.25 m
// steps, wherever the label of a cell flipped: the outline was the cells', not the boundary's. With band ends carried
// as fractions of a cell (sections.bin) the distance field's zero crossing is the boundary itself, between rows too.

const STEP = 0.25, N = 400, RUN = 10, NCELL = Math.ceil(RUN / STEP), LIGHT_BLUE = 6;
const edgeAt = (s) => 3.3 + 0.0037 * s;       // paved -> gravel, m beyond the white line: 1.5 m over the 400 m
const paintAt = (s) => 1.2 + 0.0021 * s;      // light-blue paint -> plain asphalt: 0.84 m over the 400 m
const mod = (x, m) => ((x % m) + m) % m;
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

// sections rows as the exporter writes them: integer cell ends (a cell takes the band its centre is in) or the exact
// ends as fractions of a cell (0.01)
function rows(exact) {
  const end = (e) => exact ? Math.round(e / STEP * 100) / 100 : Math.ceil(e / STEP - 0.5);
  return Array.from({ length: N }, (_, i) => [RUN, RUN,
    [end(edgeAt(i)), SURF.RUNOFF, NCELL, SURF.GRAVEL], [NCELL, SURF.GRASS],
    [end(paintAt(i)), LIGHT_BLUE, NCELL, 0], [NCELL, 0]]);
}

// The paved channel as the wheels (track.js runoffMaterial) and the shader's filtered sample read it, in metres.
function paved(map, station, e) {
  const { distances, span, count } = map;
  const x = clamp(e / STEP - 0.5, 0, span - 1), c = Math.floor(x), c1 = Math.min(c + 1, span - 1), u = x - c;
  const r0 = mod(Math.floor(station), count), r1 = (r0 + 1) % count, v = station - Math.floor(station);
  const at = (r, cc) => distances[2 * ((2 * r) * span + cc) + 1];
  return ((at(r0, c) * (1 - u) + at(r0, c1) * u) * (1 - v) + (at(r1, c) * (1 - u) + at(r1, c1) * u) * v - 128) / 32;
}

// The light-blue paint's signed distance as the shader rebuilds it from the four cells around the point (roadmesh.js).
function paint(map, station, e) {
  const { paint: P, span, count } = map;
  const pfx = clamp(e / STEP, 0.5, span - 0.5) - 0.5, x0 = Math.floor(pfx), pu = pfx - x0, x1 = Math.min(x0 + 1, span - 1);
  const r0 = mod(Math.floor(station), count), r1 = (r0 + 1) % count, pv = station - Math.floor(station);
  const sd = (r, x) => { const o = 2 * (2 * r * span + x); return (P[o] === LIGHT_BLUE ? 1 : -1) * P[o + 1] / 32; };
  return sd(r0, x0) * (1 - pu) * (1 - pv) + sd(r0, x1) * pu * (1 - pv) + sd(r1, x0) * (1 - pu) * pv + sd(r1, x1) * pu * pv;
}

// Largest distance, over stations between the rows and on them, between the field's zero crossing and the true line.
function worst(map, field, line) {
  let w = 0;
  for (let s = 20; s <= N - 20; s += 0.125) {
    const t = line(s);
    let prev = field(map, s, t - 0.6), cross = null;
    for (let e = t - 0.6 + 0.002; e <= t + 0.6; e += 0.002) {
      const f = field(map, s, e);
      if (prev > 0 && f <= 0) { cross = e - 0.002 * f / (f - prev); break; }
      prev = f;
    }
    assert.ok(cross !== null, `a boundary near ${t.toFixed(2)} m at ${s} m`);
    w = Math.max(w, Math.abs(cross - t));
  }
  return w;
}

test('run-off boundaries carried to a fraction of a cell are drawn where they are, not as cell steps', () => {
  const old = runoffMap(rows(false), STEP, 1), exact = runoffMap(rows(true), STEP, 1);
  const res = {
    surface: [worst(old, paved, edgeAt), worst(exact, paved, edgeAt)],
    paint: [worst(old, paint, paintAt), worst(exact, paint, paintAt)],
  };
  console.log(`largest boundary error, integer cells -> fractional ends: surface ${res.surface.map((v) => v.toFixed(3)).join(' -> ')} m, ` +
    `paint ${res.paint.map((v) => v.toFixed(3)).join(' -> ')} m`);
  // integer cells: a staircase of up to half a cell (0.125 m), a little rounded off by the smoothing along the track
  assert.ok(res.surface[0] > 0.08 && res.paint[0] > 0.08, 'the integer-cell map steps');
  // fractions of a cell: within the 1/32 m the distances are stored in
  assert.ok(res.surface[1] < 0.025, `surface ${res.surface[1]}`);
  assert.ok(res.paint[1] < 0.025, `paint ${res.paint[1]}`);
});

test('integer cell ends (the older format) read as before: a cell takes the band its centre is in', () => {
  const r = rows(false), map = runoffMap(r, STEP, 1);
  let checked = 0;
  for (let i = 20; i < N - 20; i++) {
    const end = r[i][2][0];
    // (rows two either side of a step are rounded by the smoothing along the track)
    if ([-2, -1, 1, 2].some((k) => r[i + k][2][0] !== end)) continue;
    checked++;
    // across the row, the paved channel changes sign on the cell edge `end`, half a cell from either centre
    assert.ok(paved(map, i, (end - 0.5) * STEP) > 0 && paved(map, i, (end + 0.5) * STEP) < 0, `row ${i}`);
    assert.ok(Math.abs(paved(map, i, (end - 0.5) * STEP) - STEP / 2) < 1 / 32 + 1e-9, `row ${i}: half a cell inside`);
  }
  assert.ok(checked > 200);
});
