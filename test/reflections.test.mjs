// The venue, the trees' grid and the cars' own colours (render/rtscene.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { gpu } from '../src/gpu/device.js';
import { MeshBuilder } from '../src/render/common.js';
import { packCarBlas } from '../src/render/bvh.js';
import { SM } from '../src/render/static.js';
import { buildCarBlas, lampPatches, treeGrid, RtScene } from '../src/render/rtscene.js';
import { SSR } from '../src/render/ssr.js';
import { CAR_CATALOG, decodeCarGeometry } from '../src/world/carassets.js';
import { turnAbout } from './rb17-mesh.mjs';
import { AERO_CHANNELS, ZONE } from '../src/world/carslot.js';
import { CAR_FERRARI_296GT3 } from '../src/world/cars/ferrari_296gt3.js';

test('reflected body normals match the Y-pole octahedron used by surface shading', () => {
  const positions = [0, 0, 0, 1, 0, 0, 0, 0, 1], indices = [0, 1, 2];
  for (const normals of [
    [1, 0, 0, 0, 1, 0, 0, 0, 1], [-1, 0, 0, 0, -1, 0, 0, 0, -1],
    [2, -4, 1, 3, 5, -7, -2, -1, -6], [2, -1, 0, 0, -1, 3, 3, 0, -2],
  ]) {
    const { tris } = packCarBlas({ body: { positions, indices, normals, zones: [ZONE.PAINT] } });
    const words = new Uint32Array(tris.buffer);
    for (const [i, offset] of [7, 11, 12].entries()) {
      const x = (words[offset] << 16 >> 16) / 32767, z = (words[offset] >> 16) / 32767;
      const y = 1 - Math.abs(x) - Math.abs(z), t = Math.max(-y, 0);
      const v = [x + (x < 0 ? t : -t), y, z + (z < 0 ? t : -t)], n = normals.slice(i * 3, i * 3 + 3);
      assert.ok(v.every((c, j) => Math.abs(c / Math.hypot(...v) - n[j] / Math.hypot(...n)) < 0.00008));
    }
  }
});

const types = [{ rh: 3, y0: 0, y1: 20, prof: [0.1, 0.4, 1, 0.8, 0.5, 0.1] }, { rh: 5, y0: -0.3, y1: 12, prof: [0.1, 1, 1, 0.8, 0.5, 0.1] }];
const plant = (x, z, type = 0, scale = 1, tint = 0.5) => [x, 7, z, 1.2, scale, type, 3.4, tint];
const read = (u) => { const f = new Float32Array(u.buffer), [typeAt, cellAt, treeAt] = u.slice(4, 7), n = f[3];
  return { f, n, size: f[2], count: u[7], typeAt, treeAt, at: (x, z) => { const w = u[cellAt * 4 + Math.floor((z - f[1]) / f[2]) * n + Math.floor((x - f[0]) / f[2])]; return Array.from({ length: w & 255 }, (_, k) => (treeAt + (w >>> 8) + k) * 4); }, u }; };

function mappedBuffers(t) {
  const { device } = gpu, usage = globalThis.GPUBufferUsage;
  t.after(() => {
    gpu.device = device;
    if (usage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = usage;
  });
  globalThis.GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 };
  gpu.device = {
    createBuffer({ size }) { const b = new ArrayBuffer(size); return { getMappedRange: () => b, unmap() {} }; },
    queue: { writeBuffer(buf, offset, src) { new Float32Array(buf.getMappedRange(), offset, src.length).set(src); } },
  };
}

function leafOrder(words, root, stride = 8) {
  const walk = i => {
    const v = words[(i + 1) * stride - 1], count = v >>> 27, first = v & 0x7ffffff;
    if (count) return Array.from({ length: count }, (_, j) => first + j);
    assert.ok(first > i && (first + 2) * stride <= words.length);
    return [...walk(first), ...walk(first + 1)];
  };
  return walk(root);
}

test('GPU node descriptors keep model roots and reordered leaf ranges separate', t => {
  mappedBuffers(t);
  const body = { positions: [], indices: [], zones: [] };
  for (let i = 0; i < 23; i++) {
    const a = i * 3;
    body.positions.push(i - 11, 0, -0.002, i - 10.9, 0, -0.002, i - 11, 0.1, -0.002);
    body.indices.push(a, a + 1, a + 2);
    body.zones[a] = i ? ZONE.PAINT : ZONE.TAILLIGHT;
  }
  const { nodes, nodeCount } = packCarBlas({ body });
  const { roots, data, triBase } = buildCarBlas([{ body }, { body }]);
  const u = new Uint32Array(data.getMappedRange()), f = new Float32Array(u.buffer);
  assert.equal(triBase, 2 * (nodeCount + 3));
  roots.forEach((root, m) => {
    assert.deepEqual(leafOrder(u, root, 4), Array.from({ length: 23 }, (_, i) => m * 23 + i));
    const base = 4 * (root - 1);
    assert.equal(root % 2, 1);
    assert.equal(f[base], 1);
    assert.equal(f[base - 5], ZONE.TAILLIGHT);
    for (let i = 0; i < nodeCount; i++) for (let a = 0; a < 3; a++) {
      const packed = u[(root + i) * 4 + a], scale = f[base + 1 + a];
      const lo = (packed & 65535) - 32768, hi = (packed >>> 16) - 32768;
      assert.equal(lo, Math.floor(nodes[i * 8 + a] * scale));
      assert.equal(hi, Math.ceil(nodes[i * 8 + 4 + a] * scale));
    }
    for (let i = 0; i < 23; i++) assert.equal(f[triBase * 4 + (m * 23 + i) * 16 + 15], 3);
  });
});

test('reflected aero reuses body triangles and poses the correct wings per car', async t => {
  mappedBuffers(t);
  const names = ['ferrari_sf26', 'redbull_rb17', 'ferrari_499p'];
  const models = await Promise.all(names.map(async id => {
    const { body, tree, articulations } = await decodeCarGeometry(CAR_CATALOG.find(m => m.id === id));
    return { body: { ...body, indices: body.levels[0] }, tree, articulations };
  }));
  const blas = buildCarBlas(models), u = new Uint32Array(blas.data.getMappedRange()), f = new Float32Array(u.buffer);
  const at = tri => 4 * blas.triBase + 16 * tri;
  const points = [];
  let first = 0;
  models.forEach(({ body, articulations }, m) => {
    const tris = leafOrder(u, blas.roots[m], 4);
    assert.equal(tris.length, body.indices.length / 3);
    assert.ok(tris.every((v, i) => v === first + i));
    first += tris.length;
    assert.ok(tris.some(tri => !(u[at(tri) + 3] & 256))); // central panels can reuse their samples
    const parts = [...new Set(articulations.filter(a => AERO_CHANNELS.includes(a.channel)).map(a => a.part))];
    assert.equal(blas.wings[m].length, parts.length);
    points[m] = parts.map((part, j) => {
      const wing = leafOrder(u, blas.wings[m][j].root, 4);
      assert.deepEqual(wing, tris.filter(tri => u[at(tri) + 3] >> 9 === j + 1));
      assert.ok(wing.length > 0 && wing.every(tri => u[at(tri) + 3] & 256));
      const vertices = [];
      for (const tri of wing) {
        const q = at(tri), a = [...f.slice(q, q + 3)];
        vertices.push(a, a.map((x, k) => x + f[q + 4 + k]), a.map((x, k) => x + f[q + 8 + k]));
      }
      return { vertices, turns: articulations.filter(a => a.part === part) };
    });
  });
  assert.equal(u.length, at(first)); // no duplicate triangles

  // Model, front, rear, brake, expected endpoint key (-1 bypasses the cache).
  const poses = [[0, 1, 1, 0, 0], [0, 0, 0, 0, 3], [0, 0.35, 0.35, 0, -1], [1, 0, 0, 1, 7], [2, 1, 1, 1, 4]];
  const ssr = new SSR(), count = poses.length, body = new Float32Array(count * 48);
  ssr.out = {}; ssr.cleared = true;
  ssr.cars = { count, visible: count, body, modelIndex: poses.map(row => row[0]), blas };
  ssr._modelBounds = blas.bounds;
  let words;
  gpu.device.queue.writeBuffer = (b, offset, src, start, size) => { if (size) words = src.slice(start, start + size); };
  poses.forEach(([, front, rear, brake], i) => {
    body.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], i * 48);
    body.set([front, rear, brake], i * 48 + 32);
  });
  const frames = 12 + 20 * 24 + 64 * 8;
  ssr.run({}, 0, false);
  poses.forEach(([m, , , , key], i) => {
    const box = 12 + i * 24, start = frames + i * 24;
    assert.equal(words[box + 3], key ? points[m].length : 0);
    if (!key) return;
    assert.equal(words[start + 7], key);
    points[m].forEach(({ vertices, turns }, j) => {
      const p = start + j * 12;
      assert.equal(words[p + 3], blas.wings[m][j].root);
      const [c, s, dy, dz] = words.slice(p + 8, p + 12);
      const rotate = turns.map(a => {
        const x = body[i * 48 + 32 + AERO_CHANNELS.indexOf(a.channel)];
        return turnAbout(a.pivot, a.axis, a.angle[0] * (1 - x) + a.angle[1] * x);
      });
      for (const [x, y, z] of vertices) {
        const expected = rotate.reduce((v, turn) => turn(v), [x, y, z]);
        const posed = [x, c * y - s * z + dy, c * z + s * y + dz];
        assert.ok(posed.every((v, k) => Math.abs(v - expected[k]) < 1e-6));
        for (const o of [box, p]) assert.ok(posed.every((v, k) => v >= words[o + k] - 1e-6 && v <= words[o + k + 4] + 1e-6));
      }
    });
  });
  poses.forEach((_, i) => body.set([1, 1, 0], i * 48 + 32));
  ssr.run({}, 0, false);
  assert.equal(words.length, frames);
  poses.forEach((_, i) => assert.equal(words[15 + 24 * i], 0));
});

test('venue rays find sparse texture coordinates after sorting and garage lamps dim independently', t => {
  mappedBuffers(t);
  const mb = new MeshBuilder(), rt = new RtScene();
  const textured = [SM.SIGN, SM.LAMP, SM.LED, SM.BELT, SM.APRON];
  const order = [SM.RAIL, ...textured, SM.LAMP, SM.GLASS, SM.PIT, SM.LAMP, SM.CONCRETE];
  for (const i of [7, 5, 1, 9, 3, 6, 10, 4, 8, 0, 2]) {
    const vert = (x, y) => mb.vertex(i * 2 + x, y, 0, 0, 0, 1, 42 + x, i + y, 1, 0.8, 0.25, order[i] / 255);
    mb.tri(vert(0, 0), vert(1, 0), vert(0, 1));
  }
  rt.addMesh(mb);
  rt.build(null, true);
  const data = rt.scene.getMappedRange(), f = new Float32Array(data), u = new Uint32Array(data);
  assert.equal(rt.count, order.length);
  assert.deepEqual(leafOrder(u, 0), order.map((_, i) => i));
  assert.equal(f.length, rt.triBase * 4 + order.length * 12 + 7 * 8);
  assert.equal(rt.lamps.length, 3);
  for (const level of [0, 0.25, 1]) {
    rt.dimLamps(i => level * i);
    for (let j = 0; j < rt.count; j++) {
      const p = rt.triBase * 4 + 12 * j, i = f[p] / 2, material = order[i], at = u[p + 7] * 4;
      assert.equal(u[p + 3] & 255, material);
      assert.equal(at > 0, textured.includes(material));
      if (!at) continue;
      const gain = material === SM.LAMP ? level * i : 1;
      assert.deepEqual([...f.slice(at, at + 6)], [42 * gain, i, 43 * gain, i, 42 * gain, i + 1]);
    }
  }
  const empty = new RtScene().build(null);
  assert.equal(empty.scene.getMappedRange().byteLength, empty.triBase * 16 + 48);
});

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
