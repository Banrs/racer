import test from 'node:test';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { Car, makeRenderState } from '../src/sim/vehicle.js';
import { classParams, makeCarParams, WEATHER_GRIP } from '../src/sim/params.js';
import assert from 'node:assert/strict';
import { setProjectorView } from '../src/render/headlights.js';
import { occluderData, indexOccluders, indexLampShadows, staticSectors, indexStaticShadows } from '../src/render/carProfile.js';
import { FogLights } from '../src/render/fogLights.js';
import { V, VIEW_FLOATS } from '../src/render/common.js';
import { Renderer } from '../src/render/renderer.js';
import { gpu } from '../src/gpu/device.js';
import { TERRAIN } from '../src/world/terrain/terraingen.js';
import { Lights, LIGHTS_PER_CELL } from '../src/render/lights.js';

test('paired 499P endplate LEDs follow the wet safety signal independently of braking', () => {
  const car = new Car(null, makeCarParams(classParams('lmh'))), state = makeRenderState();
  car.model = CAR_FERRARI_499P;
  for (const weather of ['clear', 'drying', 'rain', 'clear']) {
    car.p.tire.mu = car.p.dryTireMu * WEATHER_GRIP[weather];
    for (const brake of [0, 1]) {
      car.brake = brake;
      assert.equal(car.sampleRender(1, state).lamp, Number(weather !== 'clear'));
    }
  }
});

// A 64 m light grid (4 x 4 cells of 16 m) on a mock device that keeps the last upload of each buffer.
function setup(t) {
  const prev = { device: gpu.device, usage: globalThis.GPUBufferUsage, terrain: { ...TERRAIN } };
  globalThis.GPUBufferUsage = { COPY_SRC: 1, COPY_DST: 2, INDEX: 4, VERTEX: 8, UNIFORM: 16, STORAGE: 32 };
  const writes = new Map();
  gpu.device = {
    createBuffer: (desc) => ({ label: desc.label, size: desc.size, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, destroy() {} }),
    queue: { writeBuffer: (buf, off, data) => writes.set(buf.label, data) },
  };
  Object.assign(TERRAIN, { nearSize: 64, nearOrigin: [0, 0] });
  t.after(() => {
    gpu.device = prev.device;
    globalThis.GPUBufferUsage = prev.usage;
    for (const k of Object.keys(TERRAIN)) delete TERRAIN[k];
    Object.assign(TERRAIN, prev.terrain);
  });
  return writes;
}

// The lamp ids of cell (cx, cz) as the shaders read them: 16-bit, two to a u32, low half first.
function cellIds(cells, dim, cx, cz) {
  const base = cells[(cz * dim + cx) * 4] * 4, out = [];
  if (!base) return Array(LIGHTS_PER_CELL).fill(0xffff);
  for (let k = 0; k < LIGHTS_PER_CELL; k++) out.push((cells[base + (k >> 1)] >>> ((k & 1) * 16)) & 0xffff);
  return out;
}

test('Lights.build packs each cell all-day lamps first, then strongest first, padded with 0xffff', (t) => {
  const writes = setup(t);
  const lights = new Lights();
  const flood = (cd) => ({ pos: [24, 10, 24], at: [24, 0, 24], color: [1, 1, 1], cd, range: 30 });
  lights.addStatic(flood(1000));                                                                // 0: weak floodlight
  lights.addStatic(flood(5000));                                                                // 1: strong floodlight
  lights.addStatic({ pos: [24, 5, 24], kind: 0, color: [1, 1, 1], cd: 100, range: 20, always: true });   // 2: work light
  lights.build();
  const cells = writes.get('light-cells');
  assert.ok(cells instanceof Uint32Array);
  const occupied = Array.from({ length: 16 }, (_, i) => cells[4 * i]).filter(Boolean);
  assert.equal(cells.length, 4 * 4 * 4 + occupied.length * (LIGHTS_PER_CELL / 2 + 64));
  assert.deepEqual([...cells.slice(21, 23)], [7, 1]);
  assert.equal(cells[60], 0);
  assert.deepEqual(cellIds(cells, 4, 1, 1), [2, 1, 0, ...Array(LIGHTS_PER_CELL - 3).fill(0xffff)]);
  assert.deepEqual(cellIds(cells, 4, 3, 3), Array(LIGHTS_PER_CELL).fill(0xffff));   // out of every lamp's reach
  assert.equal(lights.anyAlways, true);
});

test('Lights.build keeps the strongest lamps of a full cell', (t) => {
  const writes = setup(t);
  const lights = new Lights();
  const n = LIGHTS_PER_CELL + 6, cds = [];
  for (let i = 0; i < n; i++) cds.push(100 + ((i * 17) % n) * 10);   // distinct, in no particular order
  for (const cd of cds) lights.addStatic({ pos: [24, 10, 24], kind: 0, color: [1, 1, 1], cd, range: 30 });
  lights.build();
  const want = cds.map((cd, i) => [cd, i]).sort((a, b) => b[0] - a[0]).slice(0, LIGHTS_PER_CELL).map(([, i]) => i);
  assert.deepEqual(cellIds(writes.get('light-cells'), 4, 1, 1), want);
  assert.equal(lights.anyAlways, false);
});

test('static cluster masks never reject a light reaching a point and preserve each slot rank', (t) => {
  const writes = setup(t), lights = new Lights();
  let seed = 1891;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const lamps = Array.from({ length: 32 }, (_, i) => {
    const pos = [24 + 30 * (rand() - 0.5), 2 + 23 * rand(), 24 + 30 * (rand() - 0.5)];
    return { pos, at: [20 + 8 * rand(), 0, 20 + 8 * rand()], kind: i % 9 ? 1 : 0, always: i % 5 === 1,
      range: 15 + 31 * rand(), color: [1, 1, 1], cd: 100 + i, outer: 6 + 98 * rand() };
  });
  for (const lamp of lamps) lights.addStatic(lamp);
  lights.build();
  const cells = writes.get('light-cells'), floats = new Float32Array(cells.buffer);
  let seen = 0, rejected = 0;
  for (let c = 0; c < 16; c++) {
    const h = c * 4, dst = 4 * cells[h], ids = cellIds(cells, 4, c % 4, c >> 2);
    if (dst === 0) continue;
    for (let k = 0; k < LIGHTS_PER_CELL; k++) {
      const lamp = lamps[ids[k]], bit = 1 << k;
      assert.equal(!!(cells[h + 1] & bit), !!lamp);
      assert.equal(!!(cells[h + 2] & bit), !!lamp?.always);
      if (!lamp) continue;
      const axis = lamp.at.map((x, i) => x - lamp.pos[i]), len = Math.hypot(...axis);
      const cosine = lamp.kind ? Math.cos(lamp.outer * Math.PI / 180) : -1;
      for (let b = 0; b < 64; b++) {
        const mask = cells[dst + 16 + b];
        if (!(mask & bit)) rejected++;
        // All eight corners belong to the closed cube, including shared faces.
        for (let v = 0; v < 8; v++) {
          const x = 16 * (c % 4) + 4 * ((b & 3) + (v & 1)) - lamp.pos[0];
          const z = 16 * (c >> 2) + 4 * (((b >> 2) & 3) + ((v >> 1) & 1)) - lamp.pos[2];
          const y = floats[h + 3] + 4 * ((b >> 4) + (v >> 2)) - lamp.pos[1];
          const dist = Math.hypot(x, y, z);
          if (dist > lamp.range || x * axis[0] + y * axis[1] + z * axis[2] < cosine * len * dist) continue;
          assert.ok(mask & bit, 'lost slot ' + k + ' in cell ' + c + ', cube ' + b);
          seen++;
        }
      }
    }
  }
  assert.ok(seen > 1000 && rejected > 1000);
});

test('the dynamic lamp masks conservatively cover sphere and cone samples, even across the outer bins', (t) => {
  setup(t);
  const lights = new Lights();
  const centre = [3418.25, 18, -2075.5];
  let seed = 5211;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const unit = () => {
    const y = 2 * rand() - 1, r = Math.sqrt(1 - y * y), a = 2 * Math.PI * rand();
    return [r * Math.sin(a), y, r * Math.cos(a)];
  };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const D = Math.SQRT1_2, axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [D, 0, D], [D, 0, -D]];
  const lamps = Array.from({ length: 32 }, (_, i) => ({
    pos: centre.map(c => c + (rand() - 0.5) * (i < 25 ? 200 : 5000)),
    range: 5 + 170 * rand(), dir: unit(), kind: i % 3, outer: 10 + 100 * rand(), spreadH: 0.3 + 0.5 * rand(),
    cd: 12000, color: [1, 1, 1], always: i % 2 === 0,
  }));
  for (const l of lamps) lights.addDynamic(l);
  lights.upload(centre);
  let culled = 0;
  for (let i = 0; i < lamps.length; i++) {
    const l = lamps[i];
    const cos = [ -1, Math.cos(l.outer * Math.PI / 180), 1 / Math.hypot(1, l.spreadH) ][l.kind];
    for (let j = 0; j < 200; j++) {
      const d = j === 0 ? l.dir : unit();
      const inside = dot(d, l.dir) >= cos;
      const r = l.range * (j % 2 ? rand() : 1);
      const p = l.pos.map((v, a) => Math.fround(v + r * d[a]) - centre[a]);
      const mask = axes.reduce((m, a, k) => m & lights.masks[k * 128 + Math.max(0, Math.min(127, Math.floor(dot(a, p) * 0.5 + 64)))], -1);
      if (inside) assert.ok(mask & (1 << i), 'lost lamp ' + i + ' at ' + p);
      else if (!(mask & (1 << i))) culled++;
    }
  }
  assert.ok(culled > 500);
});

test('fog clusters cover jittered lamps and reproduce nearest-light history for every fog tier', (t) => {
  setup(t);
  const fog = new FogLights(), lights = new Lights(), view = new Float32Array(VIEW_FLOATS);
  view.set([7241.5, 48, -3060.25], V.camPos);
  view.set([0.8, 0, 0.6], V.camRight);
  view.set([-0.36, 0.8, 0.48], V.camUp);
  view.set([0.48, 0.6, -0.64], V.camFwd);
  view.set([1.5, 0.75], V.misc);
  let seed = 8676;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  for (let i = 0; i < 32; i++) {
    const pos = Array.from({ length: 3 }, (_, k) => view[V.camPos + k] + (rand() - 0.4) * (i % 4 ? 320 : 14));
    lights.addDynamic({ pos, dir: [rand() - 0.5, rand() - 0.5, rand() - 0.5], color: [1, 1, 1], kind: i % 3,
      range: 60 + rand() * 100, outer: 30 + rand() * 80, spreadH: 0.68, cd: 300 });
  }
  lights.upload(view.subarray(V.camPos, V.camPos + 3));
  const u = lights.data;
  for (const [nx, ny, nz] of [[96, 54, 48], [160, 90, 64], [160, 90, 96]]) {
    const grid = new Float32Array([nx, ny, nz, 1, 0.8, 600, Math.log(750)]);
    const size = fog.build(view, u, grid);
    for (let i = 0; i < 3200; i++) {
      const x = Math.floor(rand() * nx), y = Math.floor(rand() * ny), z = Math.floor(rand() * nz);
      const shift = () => i % 3 ? rand() : Number(rand() < 0.5);
      const a = (2 * (x + shift()) / nx - 1) * view[V.misc], b = (1 - 2 * (y + shift()) / ny) * view[V.misc + 1];
      const depth = grid[4] * Math.exp(grid[6] * (z + shift()) / nz);
      const p = Array.from({ length: 3 }, (_, k) => Math.fround(view[V.camPos + k] + depth *
        (view[V.camFwd + k] + a * view[V.camRight + k] + b * view[V.camUp + k])));
      const j = 2 * ((z >> 1) * 60 + (y >> 4) * 10 + (x >> 4));
      assert.ok(j + 1 < size);
      let exact = 75, nearest = 75;
      for (let k = 0, o = 8; k < 32; k++, o += 16) {
        const dx = p[0] - u[o], dy = p[1] - u[o + 1], dz = p[2] - u[o + 2], d = Math.hypot(dx, dy, dz);
        const cos = [-1, u[o + 11], 1 / Math.hypot(1, u[o + 13])][u[o + 7]];
        if (d <= u[o + 3] && dx * u[o + 8] + dy * u[o + 9] + dz * u[o + 10] >= d * cos) {
          assert.ok(fog.masks[j] & (1 << k), 'lost a lamp inside its cone');
        }
        exact = Math.min(exact, d);
        if (fog.masks[j + 1] & (1 << k)) nearest = Math.min(nearest, d);
      }
      assert.equal(Math.max(18, exact), Math.max(18, nearest));
    }
  }
  lights.clearDynamic(); lights.upload();
  fog.build(view, u, [160, 90, 96, 1, 0.8, 600, Math.log(750)]);
  assert.ok(fog.masks.every(x => x === 0));
});

test('car slices include all three local radii and the full distant sun segment in both views', () => {
  const data = occluderData(), centre = [14540.527, 70, -2801.172];
  data[0] = 20;
  for (let i = 0; i < 20; i++) {
    const k = 12 + 16 * i;
    data[k] = centre[0] + (i - 10) * 38;
    data[k + 2] = centre[2] + 80 * Math.sin(i);
    data[k + 3] = 1; data[k + 7] = 1.1; data[k + 11] = 2.62;
    data[k + 8] = 0.1; data[k + 10] = -0.03;
  }
  const col = d => Math.max(0, Math.min(127, Math.floor(Math.fround(d) / 8 + 64)));
  function mask(x, z, lane) {
    return data.masks[4 * col(Math.fround(x) - data[1]) + lane]
      & data.masks[4 * (128 + col(Math.fround(z) - data[2])) + lane];
  }
  for (const sun of [[0, 1, 0], [0.6, 0, -0.8], [-1, 0, 0]]) {
    indexOccluders(data, centre, sun);
    for (let i = 0; i < 20; i++) {
      const k = 12 + 16 * i, x = data[k], z = data[k + 2], bit = 1 << i;
      const bound = Math.hypot(1, 0.55, 2.62) + 0.3;
      assert.ok(Math.abs(data[k + 15] - bound) < 1e-6);
      for (let j = 0; j < 48; j++) {
        const a = j * Math.PI / 24, u = Math.cos(a), v = Math.sin(a);
        for (const [lane, r] of [7, 22, 55].entries()) assert.ok(mask(x + r * u, z + r * v, lane) & bit);
        // A radius in the plane perpendicular to this ray, including the
        // two extended ends of the segment used by lampShadowMask.
        const rx = sun[1] === 1 ? u : -sun[2] * u, rz = sun[1] === 1 ? v : sun[0] * u;
        for (const t of [-bound, 0, 30, 60, 60 + bound]) {
          assert.ok(mask(x + .055 - sun[0] * t + bound * rx, z - .0165 - sun[2] * t + bound * rz, 3) & bit);
        }
      }
      assert.equal(mask(x, z, 0), bit, 'no other car is close enough for contact occlusion');
    }
  }
  data[0] = 0;
  indexOccluders(data, centre, [0, 1, 0]);
  assert.ok(data.masks.every(x => x === 0), 'cars removed between frames leave no stale bits');
});

test('light sectors keep tangent and wraparound casters, including in a banked field', () => {
  const cars = occluderData(), lamps = new Float32Array(8 + 16 * 32);
  const n = cars[0] = 20, light = 8 + 31 * 16;
  lamps[4] = 32; lamps[7] = 2;
  lamps.set([7420, 0.6, -3100, 160], light);
  for (let i = 0; i < n; i++) {
    const a = i * 2 * Math.PI / n, d = i ? 7 + 6 * i : 34;
    cars.set([7420 + Math.sin(a) * d, 0, -3100 - Math.cos(a) * d, 1,
      0.96, 0.28, 0, 1.2, -0.28, 0.96, 0, 2.6, 0, 0, 1, 0], 12 + i * 16);
  }
  indexOccluders(cars, [7420, 1, -3100], [0, 1, 0]);
  assert.equal(indexLampShadows(cars, lamps), cars.length);
  assert.ok(cars.byteLength <= 16384);
  const sectors = staticSectors(), fixed = new Float32Array(257 * 16);
  // The final in-table lamp shares this position but encodes an all-day
  // source (negative range). Higher IDs must use the unfiltered path.
  fixed.set(lamps.subarray(light, light + 16), 255 * 16);
  fixed[255 * 16 + 3] *= -1;
  assert.equal(indexStaticShadows(cars, fixed, 257, sectors), sectors.length);
  assert.ok(sectors.byteLength <= 65536);
  assert.deepEqual(sectors.slice(255 * 64), cars.sectors.slice(31 * 64));
  fixed[255 * 16 + 3] = 1;
  indexStaticShadows(cars, fixed, 256, sectors);
  assert.ok(sectors.slice(255 * 64).every(mask => mask === 0));
  let kept = 0, skipped = 0;
  for (let i = 0; i < n; i++) {
    const k = 12 + 16 * i, h = cars[k + 7] * 0.5;
    const x = cars[k] + h * cars[k + 8] - lamps[light], z = cars[k + 2] - lamps[light + 2];
    const a = Math.atan2(x, z), half = Math.asin(cars[k + 15] / Math.hypot(x, z));
    for (let j = -128; j <= 128; j++) {
      const q = a + (j / 64) * half, u = Math.sin(q), v = Math.cos(q);
      const t = u / (Math.abs(u) + Math.abs(v));
      const bin = Math.floor((v >= 0 ? 1 + t : 3 - t) * 16) & 63;
      const mask = cars.sectors[31 * 64 + bin];
      if (Math.abs(j) <= 64) { assert.ok(mask & (1 << i)); kept++; }
      else if (!(mask & (1 << i))) skipped++;
    }
  }
  assert.equal(kept, 2580);
  assert.ok(skipped > 100);
  cars[0] = 0;
  assert.equal(indexLampShadows(cars, lamps), cars.length - cars.sectors.length);
});

test('the wheel display occupies the correct world plane and switches off outside the cockpit', (t) => {
  setup(t);
  const screen = { centre: [-.2, .63, -.56], right: [.05, 0, 0], up: [0, .04, 0] };
  const car = { body: new Float32Array(48), count: 1, visible: 1, interior: 0, modelIndex: [0],
    models: [{ anchors: { wheelDisplay: screen }, dims: { width: 2, height: 1, length: 5 } }] };
  car.body.set([0, 0, 1, 4, 0, 1, 0, 1, -1, 0, 0, 6]);
  car.body[29] = 1; car.body[37] = .92;
  const data = occluderData();
  const r = { _cars: () => car, carData: data, sunDir: [1, 0, 0], main: { pos: [4, 1, 6] }, carUbo: {} };
  Renderer.prototype._carOccluders.call(r);
  assert.equal(data[0], 1);
  assert.deepEqual([...data.slice(4, 12)].map((v) => +v.toFixed(3)), [3.44, 1.63, 6.2, .008, 1, 0, 0, .92]);
  assert.deepEqual([...data.slice(12, 16)], [4, 1, 6, 1]);
  car.interior = -1;
  Renderer.prototype._carOccluders.call(r);
  assert.equal(data[7], 0);
});

test('Only the two leading lamps get shadow layers and switching lights off clears both', (t) => {
  setup(t);
  const lights = new Lights();
  const lamp = { pos: [0, 1, -2], dir: [0, 0, -1], kind: 2, cd: 100, range: 100, color: [1, 1, 1] };
  for (const x of [-1, 1]) lights.addDynamic({ ...lamp, pos: [x, 1, -2], owner: 4 });
  lights.addDynamic(lamp);
  lights.upload();
  assert.equal(lights.owner, 4);
  assert.equal(lights.data[4], 3);
  assert.equal(lights.data[7], 2);
  assert.equal(lights.data[8], -1);
  assert.equal(lights.data[24], 1);
  lights.clearDynamic();
  lights.addDynamic(lamp);
  lights.upload();
  assert.equal(lights.owner, -1);
  assert.equal(lights.data[4], 1);
  assert.equal(lights.data[7], 0);
});

test('Projector depth and frustum agree with the packed lamp even on a bank or near vertical', (t) => {
  setup(t);
  const view = new Renderer().main;
  const data = new Float32Array(40);
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-5, a + ' vs ' + b);
  for (const [dir, right] of [[[0, 0, -1], [0.8, 0.6, 0]], [[0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 0, -1]]]) {
    const pos = [5, 1, 10];
    const lamp = { pos, dir, right, kind: 2, cd: 20, range: 175, color: [1, 1, 1], spreadH: 0.75, spreadV: 0.34 };
    Lights.pack(data, 24, lamp);
    setProjectorView(view, data, 1);
    // Two projection rows are shared by all shading passes, including
    // the fog and rain kernels. Test an offset in the uniform array.
    const lights = new Lights();
    lights.addDynamic({ ...lamp, kind: 0 });
    lights.addDynamic(lamp);
    lights.upload();
    const start = lights.masks.byteOffset / 4 + lights.masks.length + 8;
    const basis = lights.data.subarray(start, start + 8);
    for (let i = 0; i < 3; i++) {
      close(basis[i] * lamp.spreadH, view.world[i]);
      close(basis[i + 4] * lamp.spreadV, view.world[i + 4]);
    }
    close(basis[3] * lamp.range * lamp.range, 1);
    close(basis[7], 1 / Math.hypot(1, lamp.spreadH));
    const m = view.viewProj;
    const project = (z, dx) => {
      const [x, y, w] = pos.map((v, j) => v + dir[j] * z + right[j] * dx);
      const q = [0, 1, 2, 3].map((j) => m[j]*x + m[j+4]*y + m[j+8]*w + m[j+12]);
      return q.slice(0, 3).map((c) => c / q[3]);
    };
    const edge = project(20, 15);
    close(edge[0], 1);
    close(edge[1], 0);
    close(edge[2], 1 - 0.24 / 20);
    close(project(0.24, 0)[2], 0);
    assert.equal(view.planeCount, 6);
    const far = view.planes.subarray(20);
    close(far[3] + pos.reduce((sum, v, i) => sum + far[i] * (v + 175 * dir[i]), 0), 0);
  }
});
