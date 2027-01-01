// Imported bodywork as it reaches the renderer, after quantisation and with each index list.
import test from 'node:test';
import assert from 'node:assert/strict';
import { ZONE } from '../src/world/carslot.js';
import { decodeCarGeometry } from '../src/world/carassets.js';
import { CAR_FERRARI_SF26 as sf26 } from '../src/world/cars/ferrari_sf26.js';
import { CAR_FERRARI_499P as prototype } from '../src/world/cars/ferrari_499p.js';
import { CAR_FERRARI_296GT3 as gt } from '../src/world/cars/ferrari_296gt3.js';
import { shadowIndices } from '../src/render/carlod.js';
import { liveryInk } from '../src/render/carlivery.js';
import { sub, dot, cross, corner, look } from './rb17-mesh.mjs';

test('the SF-26 wing targets sit on the carbon and move with their own blade', async () => {
  const { body } = await decodeCarGeometry(sf26);
  const { zones, parts, indices, positions: p, normals } = body, skin = [];
  for (let t = 0; t < indices.length; t += 3) {
    const i = indices[t];
    if (zones[i] !== ZONE.CARBON || p[3*i+1] < 0.76 || p[3*i+2] < 1.75) continue;
    const a = corner(body, i), e = sub(corner(body, indices[t+1]), a), f = sub(corner(body, indices[t+2]), a);
    skin.push({ part: parts[i], a, e, f, n: cross(e, f) });
  }
  const count = [0, 0];
  zones.forEach((zone, i) => {
    if (zone !== ZONE.MARKER) return;
    const q = corner(body, i), d = normals.subarray(3*i, 3*i+3);
    const moving = Math.abs(q[0]) < 0.54 && q[1] > 0.847 && q[2] > 2.1;
    assert.equal(parts[i], +moving);
    count[parts[i]]++;
    // Trace through the printed point along its normal. Because both surfaces
    // use the same rigid transform this distance holds through the entire flip.
    assert.ok(skin.some(({ part, a, e, f, n }) => {
      if (part !== parts[i]) return false;
      const det = dot(n, d);
      if (det <= 0) return false;
      const w = sub(q, a), gap = dot(n, w) / det;
      if (gap < 0 || gap > 0.001) return false;
      const u = dot(cross(w, f), d), v = dot(cross(e, w), d);
      return u >= 0 && v >= 0 && u + v <= det;
    }), `target at ${q} has a substrate within 1 mm`);
  });
  assert.deepEqual(count, [144, 144]);
});

test('the SF-26 front and rear flaps reach their bearings in every body and shadow level', async () => {
  const { body, articulations } = await decodeCarGeometry(sf26);
  const { positions: p, parts } = body;
  const shadows = [0.026, 0.10].map(cell => shadowIndices(body, cell, false, false));
  for (const indices of [body.indices, ...body.levels, ...shadows]) {
    const tolerance = indices === body.levels[1] || shadows.includes(indices) ? 0.045 : 0.008;
    for (const [channel, pin, min, max] of [['rearWing', 0.552, 0.54, 0.554], ['frontFlap', 0.557, 0.55, 0.585]]) {
      const { pivot: [, y, z], part } = articulations.find(a => a.channel === channel);
      const gap = Array(4).fill(Infinity), reach = [0, 0];
      for (const i of indices) {
        const x = Math.abs(p[3*i]), side = +(p[3*i] > 0), moving = parts[i] === part;
        if (moving) reach[side] = Math.max(reach[side], x);
        if ((!moving && parts[i]) || Math.abs(x - pin) > 0.05) continue;
        const k = 2 * side + Number(moving);
        gap[k] = Math.min(gap[k], Math.hypot(x - pin, p[3*i+1] - y, p[3*i+2] - z));
      }
      assert.ok(reach.every(x => x > min && x < max), `${channel} ends at the seam, clear of the endplate`);
      assert.ok(Math.max(...gap) < tolerance, `${channel} bearing gap ${gap}`);
    }
  }
});

test('the 296 GT3 paint band wraps around both rear corners', () => {
  for (const [width, z] of [[1, 1.72], [0.92, 1.91], [0.75, 1.96], [0.24, 2.1]]) {
    const y = Math.min(0.735, 0.6 + 0.25 * (z - 1.4));
    for (const x of [width, -width]) assert.deepEqual([0.018, -0.01, -0.1].map(d => liveryInk(gt.id, x, y + d, z)), [1, 3, 2]);
  }
});

test('the 296 GT3 and 499P leave exposed carbon outside the livery', async () => {
  function bare({ zones, positions: p }, label, select) {
    const regions = new Set();
    zones.forEach((zone, i) => { if (select(Math.abs(p[3*i]), p[3*i+1], p[3*i+2])) regions.add(zone); });
    assert.ok(!regions.has(ZONE.PAINT) && regions.has(ZONE.CARBON), label);
  }
  const { body } = await decodeCarGeometry(gt);
  bare(body, '296 diffuser', (x, y, z) => x < 0.76 && y < 0.235 && z > 1.42);
  bare(body, '296 pylons', (x, y, z) => x > 0.37 && x < 0.405 && z > 1.67 && y > 0.835 && y < 1.04);
  bare(body, '296 splitter', (x, y, z) => z < -1.7 && y < 0.112);
  const { body: hypercar } = await decodeCarGeometry(prototype);
  bare(hypercar, '499P endplates', (x, y, z) => x > 0.896 && x < 0.926 && z > 1.45 && y > 0.826);
});

for (const car of [gt, prototype, sf26]) test(`${car.id} lamps stay visible past the bodywork at every level`, async () => {
  const { body } = await decodeCarGeometry(car);
  // Count visible samples so this catches a filled-in opening, even if the LEDs survive.
  const visible = indices => {
    const lights = [0, 0, 0, 0, 0]; // rain, left/right tail, left/right head
    for (const side of (car === sf26 ? [1] : [1, -1])) {
      look([{ ...body, indices }], [0, 0, side], 0.007, (_, i, back, p) => {
        const z = body.zones[i], right = +(p[0] > 0);
        if (side > 0 && z === ZONE.RAINLIGHT) lights[0]++;
        if (side > 0 && z === ZONE.TAILLIGHT) lights[1 + right]++;
        if (side < 0 && z === ZONE.HEADLIGHT) lights[3 + right]++;
      });
    }
    return lights;
  };
  const full = visible(body.indices);
  assert.ok(full[0] && (car === sf26 || full.every(Boolean)));
  for (const level of body.levels) visible(level).forEach((n, i) => {
    assert.ok(n >= full[i] * (i === 0 ? 0.9 : i < 3 ? 0.75 : 0.35), `lamp ${i} retains ${n} of ${full[i]} samples`);
  });
});
