// The baked models (tools/bake.mjs) against what they are baked from, and the code that writes and reads their meshes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readMesh, readLevel } from '../src/core/mesh.js';
import { packCarBlas } from '../src/render/bvh.js';
import { PACK_LOD, shadowIndices } from '../src/render/carlod.js';
import { FIELD_VIEWS, FIELD_MODELS, fieldViews } from '../src/render/bodyShadows.js';
import { lensMesh } from '../src/render/cars.js';
import { FIELD } from '../src/render/carshade.js';
import { AERO_CHANNELS, RIG_CHANNELS, ZONE } from '../src/world/carslot.js';
import { CAR_CATALOG, decodeCarGeometry } from '../src/world/carassets.js';
import { buildAreteCar } from '../src/world/cars/arete.js';
import { ARETE_META, RB17_META } from '../src/world/cars/coded.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { BUILD_RANGE, PATTERN_RANGE, PZONE, SEAT_RANGE, STRIDE, loadFigure } from '../src/world/people/assets.js';
import { buildFigure } from '../src/world/people/figure.js';
import { distantFigure } from '../tools/bake/driver.mjs';
import { readDriverBody } from '../tools/bake/driverbody.mjs';
import { writeLevel, writeMesh } from '../tools/bake/meshcode.mjs';
import { staleModels } from '../tools/bake.mjs';

test('every baked model is up to date with its sources', () => {
  assert.deepEqual(staleModels(), [], 'run node tools/bake.mjs');
});

test('a mesh comes back from its asset with the same triangles, first corners and attributes', () => {
  // a crumpled sheet with a hole and a flap where three triangles share an edge, and its mirror image
  const P = [], N = [], Z = [], part = [], I = [], n = 9;
  for (const side of [1, -1]) {
    const base = Z.length;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { P.push(side * (0.1 + i / 16), Math.sin(i * j) / 8, j / 16); N.push(side * 0.6, 0.8, 0); Z.push(i < 4 ? ZONE.PAINT : ZONE.CARBON); part.push(j > 5 ? 3 : 0); }
    for (let j = 0; j + 1 < n; j++) for (let i = 0; i + 1 < n; i++) {
      if (i === 3 && j === 3) continue;
      const a = base + j * n + i, quad = [a, a + 1, a + n + 1, a, a + n + 1, a + n, ...(i === 5 && j === 5 ? [a, a + 1, a + 2 * n] : [])];
      I.push(...(side > 0 ? quad : quad.map((_, k) => quad[k - k % 3 + [0, 2, 1][k % 3]])));
    }
  }
  const mesh = { positions: Float32Array.from(P), normals: Float32Array.from(N), zones: Uint8Array.from(Z), parts: Uint8Array.from(part), indices: Uint32Array.from(I) };
  const reader = ({ streams }) => { const all = new Uint8Array(Buffer.concat(streams)); let at = 0; return (k) => all.subarray(at, at += k); };
  const written = writeMesh(mesh, { base: [0, 0, 0], step: [2 ** -14, 2 ** -14, 2 ** -14], octants: 1023, fold: true });
  const back = readMesh(written.head, reader(written)), was = new Int32Array(Z.length);
  written.id.forEach((i, v) => { was[i] = v; });
  // a triangle: its corners in the source's numbers, from the first where that says which zone it has, else from the least
  const set = (indices, zones, number) => Array.from({ length: indices.length / 3 }, (_, t) => {
    const c = [...indices.subarray(t * 3, t * 3 + 3)], mixed = new Set(c.map((v) => zones[v])).size > 1, v = c.map(number), k = mixed ? 0 : v.indexOf(Math.min(...v));
    return [v[k], v[(k + 1) % 3], v[(k + 2) % 3]].join();
  }).sort();
  assert.deepEqual(set(back.indices, back.zones, (v) => was[v]), set(mesh.indices, mesh.zones, (v) => v));
  assert.ok(written.streams[0].includes(6), 'the mirrored half is a copy');
  was.forEach((v, i) => {
    assert.ok([0, 1, 2].every((k) => Math.abs(back.positions[i * 3 + k] - P[v * 3 + k]) <= 2 ** -15 && Math.abs(back.normals[i * 3 + k] - N[v * 3 + k]) < 2e-3));
    assert.deepEqual([back.zones[i], back.parts[i]], [Z[v], part[v]]);
  });
  const some = mesh.indices.filter((_, i) => (i / 3 | 0) % 3), level = writeLevel(some, mesh.zones, written.id);
  assert.deepEqual(set(readLevel(level.head, reader(level)), back.zones, (v) => was[v]), set(some, mesh.zones, (v) => v));
});

// What a mesh is, whatever the order of its vertices and triangles: its size, its surface, and its triangles by zone.
function measure({ positions: P, zones, ao }, indices) {
  const kinds = {}, box = Array(3).fill(Infinity).concat(Array(3).fill(-Infinity));
  let area = 0, shade = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = indices.subarray(t, t + 3), e = [0, 1, 2].map((k) => P[b * 3 + k] - P[a * 3 + k]), f = [0, 1, 2].map((k) => P[c * 3 + k] - P[a * 3 + k]);
    area += Math.hypot(e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]) / 2;
    kinds[zones[a]] = (kinds[zones[a]] ?? 0) + 1;
    for (const v of [a, b, c]) { shade += ao ? ao[v] : 1; for (let k = 0; k < 3; k++) { box[k] = Math.min(box[k], P[v * 3 + k]); box[k + 3] = Math.max(box[k + 3], P[v * 3 + k]); } }
  }
  return { vertices: new Set(indices).size, triangles: indices.length / 3, area, shade: shade / indices.length, box, kinds };
}
const near = (a, b, path) => {
  if (typeof a === 'number') assert.ok(Math.abs(a - b) < 1e-6, `${path}: ${b} for ${a}`);
  else if (a && typeof a === 'object') { assert.equal(Object.keys(b ?? {}).length, Object.keys(a).length, path); for (const k of Object.keys(a)) near(a[k], b[k], `${path}.${k}`); }
  else assert.equal(b, a, path);
};
for (const [meta, generate] of [[RB17_META, buildRB17Car], [ARETE_META, buildAreteCar]]) test(`the baked ${meta.id} is what its generator draws`, async () => {
  const drawn = generate(), car = await decodeCarGeometry(meta);
  for (const name of ['body', 'wheel', 'wheelRear', 'glazing', 'lampCovers']) {
    if (!drawn[name]?.indices.length) { assert.equal(car[name], undefined, name); continue; }
    const a = measure(drawn[name], drawn[name].indices), b = measure(car[name], car[name].indices);
    assert.deepEqual([b.vertices, b.triangles, b.kinds], [a.vertices, a.triangles, a.kinds], name);
    assert.equal(car[name].zones.length, b.vertices, `${name}: no vertex is idle`);
    assert.ok(Math.abs(b.area / a.area - 1) < 5e-4 && Math.abs(b.shade - a.shade) < 0.002, `${name}: ${b.area} m2 for ${a.area}, occlusion ${b.shade} for ${a.shade}`);
    a.box.forEach((v, k) => assert.ok(Math.abs(b.box[k] - v) < 4e-5, `${name}: bounds ${b.box} for ${a.box}`));
  }
  for (const key of ['dims', 'articulations', 'anchors', 'mirrorOptics', 'wiper', 'interiorCut']) near(drawn[key] ?? null, car[key] ?? null, key);
  // every moving part has the vertices it was given
  const count = ({ parts, indices }, part) => new Set(indices.filter((v) => parts[v] === part)).size;
  for (const { channel, part } of car.articulations) {
    assert.ok([...AERO_CHANNELS, ...RIG_CHANNELS].includes(channel));
    if (part) assert.equal(count(car.body, part), count(drawn.body, part), `part ${part}`);
  }
});

// Every reduced face must belong to one moving part. Count by first corner, as the shader does.
function materials({ zones: z, parts: p }, list) {
  const groups = new Map();
  for (let t = 0; t < list.length; t += 3) {
    const a = list[t], b = list[t+1], c = list[t+2];
    if (a === b || a === c || b === c) assert.fail('collapsed triangle');
    if (p && (p[a] !== p[b] || p[b] !== p[c])) assert.fail('triangle bridges independent parts');
    const id = (p?.[a] || 0) * 256 + z[a];
    groups.set(id, (groups.get(id) || 0) + 1);
  }
  return groups;
}

// Check the rotating tyre, including the phase between quarter turns.
function outline({ positions: p, zones }, list) {
  return Array.from({ length: 48 }, (_, phase) => {
    const a = phase * Math.PI / 24, y = Math.cos(a), z = Math.sin(a);
    let r = 0;
    for (const i of list) if (zones[i] === ZONE.TYRE) r = Math.max(r, y * p[3*i+1] + z * p[3*i+2]);
    return r;
  });
}

test('every car has its levels, a plan for its hierarchy and its shade', async () => {
  // All directional projections share the last headlamp layer. An
  // oversized model would write into another light direction's tile.
  const frames = fieldViews();
  assert.ok(CAR_CATALOG.length <= FIELD_MODELS && FIELD_MODELS * FIELD_VIEWS <= 12 * 16);
  assert.equal(frames.length, FIELD_VIEWS * 12);
  for (const meta of CAR_CATALOG) {
    const car = await decodeCarGeometry(meta);
    const { body, wheel, wheelRear, interiorCut, tree, shade, glazing, lampCovers } = car;
    const lenses = lensMesh(car);
    if (glazing || lampCovers) {
      const { mesh, canopy, screens } = lenses;
      assert.equal(canopy, glazing?.indices.length || 0);
      if (canopy) {
        assert.deepEqual(mesh.indexData.slice(0, canopy), Uint32Array.from(glazing.indices));
        for (let v = 0; v < glazing.zones.length; v++) {
          assert.equal(mesh.f32[8 * v], glazing.positions[3 * v]);
          assert.equal(mesh.u8[32 * v + 30], glazing.parts?.[v] || 0);
        }
      }
      const end = canopy + (lampCovers?.indices.length || 0);
      assert.equal(mesh.icount, end + (screens ? 839 * 3 : 0));
      assert.ok(mesh.indexData.every((v, i) => v < mesh.vcount &&
        mesh.u8[v * 32 + 29] === (i < canopy ? ZONE.GLASS : i < end ? ZONE.LENS : ZONE.GRILLE)));
    } else assert.equal(lenses, null);
    for (const [mesh, budgets] of [[body, [34000, 9600, 198000]], [wheel, [4700, 1775]], [wheelRear, [4700, 1775]]]) {
      if (!mesh) continue;
      const isWheel = mesh !== body, radius = isWheel && outline(mesh, mesh.indices);
      const full = materials(mesh, mesh.indices);
      if (!isWheel && meta.id === 'ferrari_296gt3') {
        assert.equal(body.zones.filter(z => z === ZONE.GRILLE).length, 685);
        assert.equal(full.get(ZONE.GRILLE), 839, 'ten rigid cooling screens');
      }
      assert.equal(mesh.levels.length, budgets.length);
      budgets.forEach((most, l) => {
        const level = mesh.levels[l], pack = l === PACK_LOD - 1;
        assert.ok(level && level.length <= most * 3 && level.every(v => v < mesh.zones.length), meta.id);
        const reduced = materials(mesh, level);
        assert.deepEqual(new Set(reduced.keys()), new Set(full.keys()), meta.id);
        for (const [key, count] of full) {
          if ((pack || count <= 256) && [ZONE.DISPLAY, ZONE.REARVIEW, ZONE.SHIFTLED, ZONE.STATUSLED, ZONE.RAINLIGHT,
            ZONE.MIRRORLIGHT, ZONE.HEADLIGHT, ZONE.DRL, ZONE.TAILLIGHT, ZONE.MIRROR].includes(key % 256)) {
            assert.equal(reduced.get(key), count, meta.id + ' lamp or instrument lost');
          }
        }
        if (pack) {
          assert.ok(level.length < mesh.indices.length * 0.45 && level.length > mesh.levels[0].length);
          return;
        }
        assert.ok(level.length < (l ? mesh.levels[0] : mesh.indices).length);
        if (isWheel) outline(mesh, level).forEach((r, i) => assert.ok(Math.abs(radius[i] - r) < [0.003, 0.01][l], meta.id + ' tyre outline'));
        const open = !isWheel && interiorCut;
        const shadow = shadowIndices(mesh, (isWheel ? [0.032, 0.066] : [0.026, 0.10])[l], isWheel, open);
        assert.ok(shadow.length > 0 && shadow.length < level.length, meta.id + ' depth budget');
        assert.ok(shadow.every(v => v < mesh.zones.length && !(open && mesh.zones[v] === ZONE.GLASS)), meta.id);
      });
    }
    const bounds = [0, 0, 0], p = body.positions;
    for (const v of body.levels[0] || body.indices) {
      bounds[0] = Math.max(bounds[0], Math.abs(p[3*v]));
      bounds[1] = Math.max(bounds[1], Math.abs(p[3*v+1] - 0.75));
      bounds[2] = Math.max(bounds[2], Math.abs(p[3*v+2] + 0.17));
    }
    for (let v = 0; v < frames.length; v += 12) {
      for (const k of [v, v+4, v+8]) {
        const half = bounds.reduce((s, a, j) => s + a * Math.abs(frames[k+j]), 0);
        assert.ok(half < (k === v+8 ? 4 : 0.49), meta.id + ' light projection ' + v/12);
      }
      assert.ok(Math.abs(Math.hypot(...frames.subarray(v+8, v+11)) - 1) < 1e-6);
    }
    // followed, the plan gives the tree that a search gives
    const medium = { ...body, indices: body.levels[0] ?? body.indices }, a = packCarBlas({ body: medium, tree }), b = packCarBlas({ body: medium });
    assert.ok(Buffer.from(a.nodes.buffer, 0, a.nodes.byteLength).equals(Buffer.from(b.nodes.buffer, 0, b.nodes.byteLength)), meta.id);
    assert.equal(shade.length, FIELD * 2);
    assert.ok(shade.every((v) => v >= 0 && v <= 1) && shade[((52 * 30) + 2) * 2] < 0.2, 'dark beneath its middle');
  }
});

test('the baked driver is the figure built round the stored body', async () => {
  const drawn = buildFigure(readDriverBody()), figure = await loadFigure(), distant = distantFigure(drawn);
  const words = STRIDE / 4, f32 = new Float32Array(figure.vertices), i16 = new Int16Array(figure.vertices), u8 = new Uint8Array(figure.vertices);
  const { near, far } = drawn;
  assert.deepEqual([figure.near, figure.own, figure.belts, figure.far, figure.farBelts, figure.distant, figure.distantBelts],
    [near.indices.length, near.own, near.belts, far.indices.length, far.belts, distant.indices.length, distant.belts]);
  // each run of its indices: over its corners the same mean of every number a vertex has, and of the zones of the first ones, which a triangle takes
  const vector = (list, i, k, range) => Math.round(list[i * 3 + k] / range * 32767);
  const had = (i) => [0, 1, 2].flatMap((k) => [drawn.positions[i * 3 + k] * 32767, vector(drawn.build, i, k, BUILD_RANGE), vector(drawn.seat, i, k, SEAT_RANGE), vector(drawn.pattern, i, k, PATTERN_RANGE)])
    .concat(drawn.side[i], drawn.zones[i], drawn.hollow[i] * 255, drawn.seatHollow[i] * 255, ...drawn.joints.subarray(i * 4, i * 4 + 4), ...drawn.weights.subarray(i * 4, i * 4 + 4), ...drawn.flex.subarray(i * 4, i * 4 + 4));
  const has = (i) => { const h = i * STRIDE / 2, b = i * STRIDE; return [0, 1, 2].flatMap((k) => [f32[i * words + k] * 32767, i16[h + 6 + k], i16[h + 10 + k], i16[h + 18 + k]]).concat(i16[h + 9] / 32767 * 127, ...u8.subarray(b + 52, b + 55), ...u8.subarray(b + 44, b + 52), ...u8.subarray(b + 56, b + 60)); };
  const mean = (list, numbers) => { const sum = Array(28).fill(0); list.forEach((v, i) => numbers(v).forEach((x, k) => { sum[k] += x * (k === 13 && i % 3 ? 0 : 1) / list.length; })); return sum; };
  let at = 0;
  for (const [list, ends] of [[near.indices, [near.belts, near.own, near.indices.length]], [far.indices, [far.belts, far.indices.length]], [distant.indices, [distant.belts, distant.indices.length]]]) {
    ends.forEach((end, k) => {
      const from = ends[k - 1] ?? 0, a = mean(list.subarray(from, end), had), b = mean(figure.indices.subarray(at + from, at + end), has);
      a.forEach((v, j) => assert.ok(Math.abs(v - b[j]) < (j < 12 ? [0.5, 12.5, 2, 0.5][j % 4] : 0.5) + 0.01, `run ${from}, number ${j}: ${b[j]} for ${v}`));
    });
    at += list.length;
  }
  assert.ok(at === figure.indices.length && figure.indices.every((v) => v < figure.count));
  // unit normals of both shapes: the overall's turn with its folds, the kit's do not
  const same = (i) => i16[i * STRIDE / 2 + 14] === i16[i * STRIDE / 2 + 16] && i16[i * STRIDE / 2 + 15] === i16[i * STRIDE / 2 + 17];
  for (let i = 0; i < figure.count; i++) if (u8[i * STRIDE + 52] === PZONE.SHELL) assert.ok(same(i));
});
