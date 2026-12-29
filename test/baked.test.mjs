// The baked models (tools/bake.mjs) against what they are baked from, and the code that writes and reads their meshes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readMesh, readLevel } from '../src/core/mesh.js';
import { packCarBlas } from '../src/render/bvh.js';
import { PACK_LOD } from '../src/render/carlod.js';
import { FIELD } from '../src/render/carshade.js';
import { AERO_CHANNELS, RIG_CHANNELS, ZONE } from '../src/world/carslot.js';
import { CAR_CATALOG, decodeCarGeometry } from '../src/world/carassets.js';
import { buildAreteCar } from '../src/world/cars/arete.js';
import { ARETE_META } from '../src/world/cars/coded.js';
import { CAR_REDBULL_RB17 } from '../src/world/cars/redbull_rb17.js';
import { BUILD_RANGE, PATTERN_RANGE, PZONE, SEAT_RANGE, STRIDE, loadFigure } from '../src/world/people/assets.js';
import { buildFigure } from '../src/world/people/figure.js';
import { distantFigure } from '../tools/bake/driver.mjs';
import { readDriverBody } from '../tools/bake/driverbody.mjs';
import { writeLevel, writeMesh } from '../tools/bake/meshcode.mjs';
import { staleModels } from '../tools/bake.mjs';
import { readRB17 } from '../tools/rb17/model.mjs';
import { look } from './rb17-mesh.mjs';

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

test('a piece that only touches a mirrored one is written too', () => {
  // two triangles that share a corner, and their mirror images the other way round
  const right = [[1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 0, 1], [2, 1, 1]], places = [...right, ...right.map(([x, y, z]) => [-x, y, z])];
  const mesh = { positions: Float32Array.from(places.flat()), normals: Float32Array.from(places.flatMap(() => [0, 1, 0])), zones: new Uint8Array(10), indices: Uint32Array.of(0, 1, 2, 0, 3, 4, 5, 9, 8, 5, 7, 6) };
  const { head, streams } = writeMesh(mesh, { base: [0, 0, 0], step: [1, 1, 1], octants: 1023, fold: true }), all = new Uint8Array(Buffer.concat(streams));
  let at = 0;
  const back = readMesh(head, (k) => all.subarray(at, at += k)), list = ({ positions, indices }) => Array.from({ length: indices.length / 3 }, (_, t) => {
    const c = [0, 1, 2].map((k) => positions.subarray(indices[t * 3 + k] * 3, indices[t * 3 + k] * 3 + 3).join()), k = c.indexOf([...c].sort()[0]);
    return [c[k], c[(k + 1) % 3], c[(k + 2) % 3]].join(' ');
  }).sort();
  assert.deepEqual(list(back), list(mesh));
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
for (const [meta, source] of [[CAR_REDBULL_RB17, readRB17], [ARETE_META, buildAreteCar]]) test(`the baked ${meta.id} is the model it is made from`, async () => {
  const drawn = source(), car = await decodeCarGeometry(meta);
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

test('every car has its levels, a plan for its hierarchy and its shade', async () => {
  for (const meta of CAR_CATALOG) {
    const { body, wheel, wheelRear, tree, shade } = await decodeCarGeometry(meta);
    for (const [mesh, budgets] of [[body, [45000, 12000]], [wheel, [6500, 2400]], [wheelRear, [6500, 2400]]]) {
      if (!mesh) continue;
      let before = mesh.indices;
      budgets.forEach((most, l) => {
        const level = mesh.levels[l] ?? before;
        assert.ok(level.length <= before.length && level.length <= most * 3 * 1.33 && level.every((v) => v < mesh.zones.length), meta.id);
        before = level;
      });
    }
    const pack = body.levels[PACK_LOD - 1];
    assert.equal(!!pack, body.indices.length > 1500000);
    if (pack) assert.ok(pack.length < body.indices.length * 0.7 && pack.length > body.levels[0].length);
    // followed, the plan gives the tree that a search gives
    const medium = { ...body, indices: body.levels[0] ?? body.indices }, a = packCarBlas({ body: medium, tree }), b = packCarBlas({ body: medium });
    assert.ok(Buffer.from(a.nodes.buffer, 0, a.nodes.byteLength).equals(Buffer.from(b.nodes.buffer, 0, b.nodes.byteLength)), meta.id);
    assert.equal(shade.length, FIELD * 2);
    assert.ok(shade.every((v) => v >= 0 && v <= 1) && shade[((52 * 30) + 2) * 2] < 0.2, 'dark beneath its middle');
  }
});

test('the RB17 seen from afar shows no carbon through its paint', async () => {
  const { body } = await decodeCarGeometry(CAR_REDBULL_RB17), paint = (indices, direction) => {
    let n = 0;
    look([{ ...body, indices }], direction, 0.006, (_, i) => { if (body.zones[i] === ZONE.PAINT) n++; });
    return n;
  };
  for (const direction of [[1, 0.1, 0], [0, 0.2, -1], [1, 0.5, 1]]) {
    const all = paint(body.indices, direction);
    [0.01, 0.08].forEach((least, l) => { const left = paint(body.levels[l], direction) / all; assert.ok(left > 1 - least, `level ${l + 1} keeps ${left} of its paint from ${direction}`); });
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
