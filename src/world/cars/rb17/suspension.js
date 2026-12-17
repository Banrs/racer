// The exposed wishbones are one carbon moulding each. The two sections
// develop into a common aerofoil before the material turns round the throat.
// In the studio views 005, 007, 008 and 013 the last edge is almost a line.
// All airfoil station tables below are in millimetres [w, s1, h1, s2, h2].
import { ZONE } from '../../carslot.js';
import { analyticSurface, emitThickSurface, pchipPts, cubicPts, lerp, linspace, sstep, sstep5, vAdd, vSub, vScale, vCross, vNorm, vDot, vLen, emitStationLoft } from './cad.js';
import { PKG, SUSP_PTS } from './package.js';

const { front, rear } = SUSP_PTS;
const mm = p => vScale(p, .001);
const chord = [0, .106, .29, .56, .83, 1];
const depth = pchipPts([[0, .78], [.116, .945], [.278, 1], [.55, .844], [.82, .405], [1, .118]]);
const linear = (a, b, t) => vAdd(a, vScale(vSub(b, a), t));
const tangent = (a, b, c) => {
  if (!a) return vNorm(vSub(c, b));
  if (!c) return vNorm(vSub(b, a));
  const u = vSub(b, a), v = vSub(c, b);
  return vNorm(vAdd(vScale(vNorm(u), vLen(v)), vScale(vNorm(v), vLen(u))));
};

// The tips and the bearing bosses share centres with the upright. Flatten
// the chord into a short tongue where it enters the machined clevis.
function bearing(point) {
  const [s, w, z] = vScale(point, 1000);
  return [w - 13, s - 9, z, s + 9, z];
}

// A countersunk cap let into the laminate. Carry the cut through the
// skin itself, with a short chamfer and a recessed hex in the head.
function socket(mesh, q, outside, u, v) {
  const p = linear(linear(q[0].p[0], q[1].p[0], u), linear(q[3].p[0], q[2].p[0], u), v);
  const n = vNorm(linear(linear(q[0].n[0], q[1].n[0], u), linear(q[3].n[0], q[2].n[0], u), v));
  const t = vNorm(vCross([0, 1, 0], n)), b = vCross(n, t);
  const ring = (count, radius, h, zone, slope = 0) => Array.from({ length: count }, (_, i) => {
    const angle = Math.PI * (i * 2 / count - .75);
    const side = vAdd(vScale(t, Math.cos(angle)), vScale(b, Math.sin(angle)));
    return mesh.v(mm(vAdd(p, vAdd(vScale(side, radius), vScale(n, h)))), vAdd(n, vScale(side, slope)), zone, .73);
  });
  const join = (outer, inner) => {
    for (let i = 0; i < outer.length; i++) mesh.quad(outer.at(i - 1), outer[i], inner[i], inner.at(i - 1));
  };
  const rim = ring(12, 3.65, 0, ZONE.CARBON);
  for (let j = 0; j < 4; j++) {
    const l = outside[j], r = outside[(j + 1) % 4], i = j * 3;
    mesh.tri(l, r, rim[i + 1]);
    mesh.tri(l, rim[i + 1], rim[i]);
    mesh.tri(r, rim[i + 2], rim[i + 1]);
    mesh.tri(r, rim[(i + 3) % 12], rim[i + 2]);
  }
  join(ring(12, 3.65, 0, ZONE.TRIM, -.75), ring(12, 3.18, -.35, ZONE.TRIM, -.75));
  const edge = ring(12, 3.18, -.35, ZONE.TRIM), hex = ring(6, 1.26, -.35, ZONE.TRIM);
  for (let i = 0; i < 6; i++) {
    const j = 2 * i, k = (i + 1) % 6;
    mesh.tri(edge[j], edge[j + 1], hex[i]);
    mesh.tri(edge[j + 1], hex[k], hex[i]);
    mesh.tri(edge[j + 1], edge[(j + 2) % 12], hex[k]);
  }
  join(ring(6, 1.26, -.35, ZONE.TRIM, -2), ring(6, 1.14, -1.13, ZONE.TRIM, -2));
  const base = ring(6, 1.14, -1.13, ZONE.TRIM);
  for (let i = 2; i < base.length; i++) mesh.tri(base[0], base[i - 1], base[i]);
}

function foil(mesh, thickness, lower = false) {
  const faces = [], paths = [], ends = [];
  const addPoint = (s, w, h, half, run, dx, dy) => ({
    p: [[s, w, h + half], [s, w, h - half]], r: run, dir: [dx, dy, 0],
    a: [[0, 0, 0], [0, 0, 0]], n: [], id: [],
  });
  const strip = (u, v, trim = false) => {
    for (let j = 1; j < u.length; j++) faces.push({ q: [u[j - 1], u[j], v[j], v[j - 1]], trim });
  };
  // A section starts and ends at the tangencies of the edge rolls.
  // On the inside bend we steer the roll into the throat in plan view.
  const rib = (row, fractions = chord, join = null, boot = null, tip = 0) => {
    const [w, a, h, b, z] = row, lift = boot?.build ?? 0;
    const head = lerp(boot ? thickness + lift * .85 : thickness, 3, tip);
    const tail = lerp(1 + .88 * lift, 3, tip);
    const span = (boot?.extra ?? 0);
    const x0 = a - span + head, x1 = b + span - tail;
    return fractions.map(t => {
      const s = lerp(x0, x1, t), k = (s - a) / (b - a);
      let y = w, height = lerp(h, z, k), dir = t < .5 ? [-1, 0] : [1, 0];
      let half = lerp(thickness * depth.eval(t), 5 + 1.2 * Math.sin(t * Math.PI), tip) + lift;
      let run = t < .5 ? head : tail;
      if (join) {
        const { lead, end, blend, turn, aft } = join;
        const r = (s - lead[0] - thickness) / (end[0] - 1 - lead[0] - thickness);
        height = lerp(height, lerp(lead[1], end[1], (s - lead[0]) / (end[0] - lead[0])), blend);
        half = lerp(half, thickness * depth.eval(r), blend);
        if (t === (aft ? 0 : 1)) {
          run = lerp(run, thickness * .94, blend);
          dir = [(aft ? -1 : 1) * Math.cos(turn), -Math.sin(turn)];
        }
      }
      if (boot) {
        const shift = boot.shift * (t - .5);
        y += shift;
        height += boot.slope * shift;
      }
      return addPoint(s, y, height, half, run, ...dir);
    });
  };
  // The rubber seal grows out of the same section. There is no closed
  // extra blade buried in it. The last two rows form the mounting bead.
  function collar(rows, { root, tilt = 0, flare = 4, width = 6, slope, sweep } = {}) {
    const [w, a, h, b, z] = rows[0];
    const [y, c, l, d, r] = rows[1];
    const rake = sweep ?? ((c - a) + (d - b)) / (2 * (y - w));
    const pitch = slope ?? ((l - h) + (r - z)) / (2 * (y - w));
    const sleeve = root == null ? [] : [
      [root, flare + .6, width, tilt], [root + 5.5, flare + .5, width, tilt],
      [root + 7, flare, width - .4, tilt], [root + 11, 2.6, 2.6, tilt * .92],
      [lerp(root + 9, w, .45), 1.15, 1.25, tilt * .54], [w - 1.4, .94, .65, 0], [w - .45, .69, .48, 0],
    ].map(([x, build, extra, shift]) => {
      const ds = rake * (x - w), dh = pitch * (x - w);
      return rib([x, a + ds, h + dh, b + ds, z + dh], chord, null, { build, extra, shift, slope: pitch });
    });
    return sleeve;
  }
  function skin(ribs, count) {
    for (let j = 1; j < ribs.length; j++) strip(ribs[j - 1], ribs[j], j <= count);
    ends.push([ribs[0], false]);
  }
  const side = (rows, index) => rows.map(r => r.at(index));
  const sweep = (rows, direction, trim = 0) => {
    const points = direction > 0 ? rows : rows.slice().reverse();
    paths.push(direction > 0 ? { points, trim } : { points, trim: 0, reverseTrim: trim });
  };
  function neck(rows, tip, start, ratios) {
    const continuation = [start];
    for (const row of [...rows, bearing(tip)]) {
      const u = sstep5(tip[1] * 1000 - 68, tip[1] * 1000 - 16, row[0]);
      const f = ratios.map((x, i) => lerp(x, i / (ratios.length - 1), u * .76));
      const next = rib(row, f, null, null, u);
      strip(continuation.at(-1), next);
      continuation.push(next);
    }
    ends.push([continuation.at(-1), true]);
    return continuation.slice(1);
  }
  function link(rows, tip, mount) {
    const sleeve = collar(rows, mount), cuts = [...sleeve, rib(rows[0])];
    skin(cuts, sleeve.length);
    cuts.push(...neck(rows.slice(1), tip, cuts.at(-1), chord));
    sweep(side(cuts, 0), -1, sleeve.length);
    sweep(side(cuts, -1), 1, sleeve.length);
  }

  // At the throat the two inside rims turn toward one another and
  // continue directly round the U. The outer two rails carry on to the hub.
  function fork(fore, aft, throat, stem, tip, mounts) {
    const y = throat.at(-1)[0], start = throat[0][0];
    const legs = [fore, aft].map((table, i) => {
      const sleeve = collar(table, mounts?.[i]);
      const cuts = table.map(row => rib(row));
      for (const [w, a, h, b, z, c, f, d, g, turn] of throat) {
        const lead = [a, h], end = [b, z];
        const blend = sstep(start, y, w);
        const segment = i ? [w, d, g, b, z] : [w, a, h, c, f];
        cuts.push(rib(segment, chord, { lead, end, blend, turn: turn * Math.PI / 180, aft: i }));
      }
      const all = [...sleeve, ...cuts];
      skin(all, sleeve.length);
      return { all, outer: side(all, i ? -1 : 0), inner: side(all, i ? 0 : -1), size: sleeve.length };
    });
    const [a, b] = legs;
    const merged = a.all.at(-1).concat(b.all.at(-1));
    const u = merged[0].p[0][0], v = merged.at(-1).p[0][0];
    const f = merged.map(q => (q.p[0][0] - u) / (v - u));
    const out = neck(stem, tip, merged, f);
    sweep(a.outer.concat(side(out, 0)), -1, a.size);
    sweep(b.outer.concat(side(out, -1)), 1, b.size);
    paths.push({ points: a.inner.concat(b.inner.slice().reverse()), trim: a.size, reverseTrim: b.size });
  }

  function finish(holes = []) {
    // Accumulate a tangent plane on each side of every section, including
    // the common rib at the fork. The return leaves this exact plane.
    for (const { q } of faces) for (let side = 0; side < 2; side++) {
      for (let j = 0; j < 4; j++) {
        const p = q[j], a = vSub(q[(j + 1) % 4].p[side], p.p[side]), b = vSub(q.at(j - 1).p[side], p.p[side]);
        const normal = vNorm(vCross(a, b));
        p.a[side] = vAdd(p.a[side], vScale(normal, 1 / (vLen(a) * vLen(b))));
      }
    }
    const vertex = (p, n, boot, ao = .77) => mesh.v(mm(p), n, boot ? ZONE.TRIM : ZONE.CARBON, ao);
    const node = (q, side, boot) => {
      q.n[side] ??= vScale(vNorm(q.a[side]), side ? -1 : 1);
      return q.id[side + (boot ? 2 : 0)] ??= vertex(q.p[side], q.n[side], boot, side ? .62 : .77);
    };
    for (const { q, trim } of faces) {
      const cap = q.map(p => node(p, 0, trim));
      const [a, b, c, d] = q.map(k => k.p[0]);
      const cut = holes.find(([s, w]) => {
        if (w <= a[1] || w >= d[1]) return false;
        const f = (w - a[1]) / (d[1] - a[1]);
        return s > lerp(a[0], d[0], f) && s < lerp(b[0], c[0], f);
      });
      if (cut) {
        const v = (cut[1] - a[1]) / (d[1] - a[1]);
        const x = lerp(a[0], d[0], v);
        socket(mesh, q, cap, (cut[0] - x) / (lerp(b[0], c[0], v) - x), v);
      } else mesh.quad(...cap);
      mesh.quad(...q.map(p => node(p, 1, trim)).reverse());
    }
    for (const { points, trim, reverseTrim = 0 } of paths) {
      const steps = lower ? 5 : 7;
      for (const q of points) {
        const [a, b] = q.p, [up, down] = q.n;
        const reach = vScale(q.dir, q.r);
        const rise = n => -vDot(reach, n) / n[2];
        // Cubic correction to an elliptic return, matching both skin slopes.
        q.edge = linspace(0, Math.PI, steps + 1).map((angle, j) => {
          if (!j) return a;
          if (j === steps) return b;
          const k = .5 - .5 * Math.cos(angle);
          const r = vAdd(linear(a, b, k), vScale(reach, Math.sin(angle)));
          r[2] += lerp(rise(up), rise(down), k) * Math.sin(angle);
          return r;
        });
      }
      for (let i = 0; i < points.length; i++) {
        const q = points[i];
        q.normals = q.edge.map((p, j) => {
          if (j === 0) return q.n[0];
          if (j === steps) return q.n[1];
          const along = tangent(points[i - 1]?.edge[j], p, points[i + 1]?.edge[j]);
          return vNorm(vCross(tangent(q.edge[j - 1], p, q.edge[j + 1]), along));
        });
        q.indices = boot => q.edge.map((p, j) => {
          if (!j || j === steps) return node(q, j === steps ? 1 : 0, boot);
          const key = (boot ? 32 : 16) + j;
          return q.id[key] ??= vertex(p, q.normals[j], boot);
        });
      }
      for (let j = 1; j < points.length; j++) {
        const boot = j <= trim || j >= points.length - reverseTrim;
        const a = points[j - 1].indices(boot), b = points[j].indices(boot);
        for (let i = 1; i < a.length; i++) mesh.quad(a[i - 1], a[i], b[i], b[i - 1]);
      }
    }
    for (const [cut, outer] of ends) {
      // Triangulate the end on matching chord stations. Even the narrow
      // tongue of the bearing retains the full return of the moulding.
      const n = vNorm([cut[0].p[0][1] - cut.at(-1).p[0][1], cut.at(-1).p[0][0] - cut[0].p[0][0], 0]);
      const cap = p => vertex(p, vScale(n, outer ? 1 : -1), !outer, .5);
      const tri = (a, b, c) => outer ? mesh.tri(a, b, c) : mesh.tri(a, c, b);
      const u = cut.map(q => cap(q.p[0])), v = cut.map(q => cap(q.p[1]));
      for (let i = 1; i < cut.length; i++) {
        tri(u[i - 1], u[i], v[i]);
        tri(u[i - 1], v[i], v[i - 1]);
      }
      for (const j of [0, -1]) {
        const ring = cut.at(j).edge.map(cap);
        if (j === 0) ring.reverse();
        for (let i = 2; i < ring.length; i++) tri(ring[0], ring[i - 1], ring[i]);
      }
    }
  }
  return { fork, link, finish };
}

// Two continuous rails run down the outside of each fork. In the
// transition region the additional columns are the two inside edges and
// the plan angle of the return. Width and height change together there.
function addFrontUpper(mesh) {
  const wing = foil(mesh, 7.55);
  wing.fork([
    [318, -1752, 565.3, -1661, 572.9],
    [354, -1735, 562.7, -1643.3, 570.0], [391, -1717, 559.9, -1625, 566.9],
    [426, -1700, 557.2, -1607, 563.9], [467, -1680, 554.0, -1587, 560.4],
  ], [
    [333, -1441, 526.5, -1368, 519.2],
    [368, -1455.4, 527.9, -1381, 521.4], [395, -1466, 529.2, -1391, 523.2],
    [421, -1475.3, 530.5, -1400.5, 524.8], [452, -1486, 532.4, -1412, 526.7],
  ], [
    [504, -1660, 551.1, -1433, 529.9, -1570, 557.0, -1502, 535.6, 0],
    [533, -1644, 548.9, -1444, 531.8, -1556.8, 554.1, -1512.8, 537.5, 0],
    [552, -1632, 547.5, -1452, 533.0, -1549.3, 552.0, -1519, 538.8, 4],
    [566, -1622, 546.4, -1457, 533.8, -1543.8, 550.4, -1524, 539.6, 26],
    [575, -1615, 545.6, -1461, 534.3, -1537.8, 549.1, -1529.4, 540.2, 56],
    [578, -1613, 545.4, -1462, 534.4, -1529.3, 548.6, -1535, 540.5, 90],
  ], [
    [603, -1594, 543.1, -1471, 535.9],
    [636, -1574, 539.5, -1479, 536.1],
    [670, -1556, 535.4, -1484, 534.9],
    [706, -1542, 530.2, -1489, 531.8],
    [744, -1532, 526.3, -1499, 527.3],
    [762, -1527, 525.2, -1504, 525.6],
  ], front.upperOut, [
    { root: 260, tilt: 13, sweep: .44, slope: -.045, flare: 3.9 },
    { root: 299, tilt: 22, sweep: -.34, slope: .053 },
  ]);
  wing.finish();
}

function addTrackRod(mesh) {
  const wing = foil(mesh, 7.5, true);
  wing.link([
    [315, -1786, 506.4, -1708, 507.8], [400, -1771, 501.2, -1693, 504.8],
    [501, -1752, 493.6, -1675, 498.6], [584, -1738, 485.5, -1660, 492.1],
    [648, -1723, 478.8, -1654, 484.2], [699, -1706, 474.5, -1654, 478.1],
    [739, -1690, 472.3, -1655, 473.7], [761, -1683, 472, -1659, 472.4],
  ], front.trackRodOut, { root: 256, tilt: 15, sweep: .17, slope: -.042 });
  wing.finish();
}

function addFrontPushRod(mesh) {
  const wing = foil(mesh, 10.1, true);
  wing.link([
    [315, -1633, 511.6, -1553, 539.8], [391, -1623, 471.4, -1545, 499.3],
    [474, -1612, 427.6, -1537, 454.6], [552, -1601, 387.1, -1529, 412.7],
    [616, -1593, 354.8, -1528, 378.1], [672, -1585, 329.7, -1533, 351],
    [723, -1572, 308.5, -1541, 320], [752, -1567, 301, -1544, 304],
  ], front.pushOut, { root: 273, tilt: 7.2, sweep: .115, slope: -.533, width: 4.5 });
  wing.finish();
}

function addFrontLower(mesh) {
  const wing = foil(mesh, 8.7, true);
  wing.fork([
    [309, -1768, 321.7, -1605, 322], [440, -1737, 312, -1600, 312],
    [556, -1704, 303.4, -1586, 302.5],
  ], [
    [354, -1492, 303.7, -1364, 282.9], [440, -1516, 301.5, -1390, 281.5],
    [554, -1550, 298.8, -1424, 279.8],
  ], [
    [612, -1684, 298.7, -1448, 278.8, -1585, 297.5, -1559, 297.1, 0],
    [642, -1673, 296.2, -1462, 278.3, -1590.7, 294.9, -1564, 295.2, 0],
    [667, -1663, 293.9, -1477, 278.1, -1596.5, 292.5, -1569, 293.1, 0],
    [687, -1654, 291.6, -1497, 278, -1601.6, 290.1, -1574, 290.4, 4],
    [701, -1647, 289.8, -1514, 278, -1597.8, 288.9, -1582.2, 288.7, 52],
    [705, -1645, 289.2, -1519, 278, -1588, 288, -1594.6, 288, 90],
  ], [
    [724, -1635, 286, -1543, 278.1], [745, -1624, 282.4, -1571, 278.7],
    [758, -1616, 280.7, -1585, 279.5],
  ], front.lowerOut, [{ root: 266, tilt: 22 }, { root: 294, tilt: 30 }]);
  wing.finish();
}

function addRearUpper(mesh) {
  const wing = foil(mesh, 8.15);
  wing.fork([
    [356, 1275, 581.6, 1385, 557.5], [368, 1287, 581.4, 1397, 557.6], [382, 1301, 581.1, 1410, 557.7],
  ], [
    [290, 1586, 583.2, 1680, 572.1], [327, 1577, 581.1, 1672, 568.1],
    [367, 1568, 579.0, 1662.4, 563.9],
  ], [
    [402, 1320.3, 580.7, 1655.1, 560.9, 1429, 557.8, 1561, 576.5, 0],
    [425, 1343.4, 580.1, 1650.0, 559.2, 1449, 558.0, 1555, 575.2, 0],
    [444, 1362.3, 579.5, 1646.7, 558.1, 1465, 558.2, 1549, 574.0, 14],
    [459, 1376.8, 578.9, 1644.3, 557.2, 1478.1, 558.5, 1539.8, 573.0, 32],
    [472, 1389.3, 578.4, 1642.5, 556.4, 1489.2, 559.0, 1526.8, 572.3, 57],
    [478.4, 1395.4, 578.2, 1641.8, 556.1, 1498.6, 559.5, 1514.7, 571.8, 78],
    [480, 1397, 578.1, 1641.7, 556.0, 1508, 560, 1503, 571.4, 90],
  ], [
    [495, 1411, 577.6, 1640.6, 555.3], [520, 1433.7, 576.9, 1639.1, 554.4],
    [552, 1461.6, 576.1, 1637.8, 553.5], [582, 1487.4, 575.3, 1637.1, 553.0],
    [618, 1518.5, 573.5, 1636.6, 552.5],
    [641, 1537, 571.8, 1636.3, 552.4], [673, 1560, 567.7, 1633.7, 552.8],
    [696, 1574, 562.1, 1626.7, 554.1], [715, 1585, 558.1, 1617, 556.4],
  ], rear.upperOut, [
    { root: 314.9, tilt: -27, sweep: .75, slope: .012, width: 7.4, flare: 5.6 },
    { root: 249.7, tilt: -13, sweep: -.24, slope: -.079, width: 7.1, flare: 5.7 },
  ]);
  wing.finish([[1606, 536], [1612.4, 600]]);
}
function addRearLower(mesh) {
  const wing = foil(mesh, 8.6, true);
  wing.fork([
    [285, 1099, 424, 1192, 430.5], [380, 1190, 385, 1283, 393],
    [468, 1286, 344, 1383, 354], [558, 1388, 304, 1460, 313],
  ], [
    [270, 1633, 279.6, 1753, 285], [429, 1590, 280, 1735, 285],
    [560, 1555, 280, 1699, 284],
  ], [
    [603, 1441, 284, 1680, 282, 1489, 291, 1550, 279.7, 0],
    [638, 1476, 270, 1658, 272, 1512, 278, 1553, 272.4, 0],
    [664, 1500, 263, 1637, 263, 1529, 269, 1561, 264.8, 0],
    [682, 1517, 258, 1621, 257, 1545, 262, 1561.7, 259.9, 42],
    [688, 1522, 256.4, 1616, 255.5, 1558, 260, 1551.5, 259.5, 90],
  ], [
    [704, 1535, 253.1, 1604, 251], [721, 1549, 248.7, 1591, 247.8],
    [728, 1555, 246.8, 1585, 246.3],
  ], rear.lowerOut, [{ root: 241, tilt: 3 }, { root: 225, tilt: -14 }]);
  wing.finish();
}

function addRearPushRod(mesh) {
  const push = foil(mesh, 8, true);
  push.link([
    [310, 1489, 557, 1552, 561], [340, 1495, 550.3, 1557, 554.1],
    [385, 1501, 529, 1559, 534], [480, 1501, 466, 1544, 471],
    [585, 1495, 387, 1535, 391], [664, 1492, 325, 1526, 328],
    [709, 1495, 287, 1518, 290],
  ], rear.pushOut, { root: 268, tilt: -9, slope: -.157, sweep: .16, width: 4 });
  push.finish();
}

function addRearToeLink(mesh) {
  const toe = foil(mesh, 7.7, true);
  toe.link([
    [268, 1758, 416.5, 1836, 419.3], [359, 1758, 414, 1834, 417],
    [446.5, 1757, 411, 1830, 414], [548, 1754, 406, 1814, 408],
    [617, 1752, 403, 1788, 404.6], [659, 1752, 401, 1779, 402.5],
    [706, 1754, 398.1, 1777, 398.9],
  ], rear.toeLinkOut, { root: 213, tilt: -11, slope: -.035, sweep: -.018 });
  toe.finish();
}

function addRearShaft(mesh) {
  // A single continuous gaiter between the differential and the shaft.
  // The ribs share their valleys and the shaft extends into the hub.
  const boot = [[222, 41], [229, 41], [231, 44], [234, 44], [238, 35], [241, 35],
    [244, 41], [247, 41], [251, 33], [254, 33], [257, 38], [260, 38], [264, 31],
    [267, 31], [270, 35], [273, 35], [277, 29], [282, 29], [283, 27], [283, 25], [286, 25], [670, 25], [734, 21], [752, 20.6], [764, 20.6]];
  const path = boot.map(([w, r]) => [w, r, 0]);
  const angles = linspace(0, Math.PI * 2, 19).slice(0, -1);
  let prev;
  boot.forEach(([w, r], i) => {
    const height = .36 + (w - 872) * .00002618 * sstep(.22, .74, w * .001);
    const dir = tangent(path[i - 1], path[i], path[i + 1]), points = angles.map(phi =>
      [1.575 + r * .001 * Math.cos(phi), w * .001, height + .001 * r * Math.sin(phi)]);
    const ring = points.map((p, j) => mesh.v(p, [dir[0] * Math.cos(angles[j]), -dir[1], dir[0] * Math.sin(angles[j])],
      w <= 283 ? ZONE.TRIM : ZONE.CARBON, .68));
    if (prev) for (let j = 0; j < ring.length; j++) mesh.quad(prev.at(j - 1), ring.at(j - 1), ring[j], prev[j]);
    if (i === 0 || i === boot.length - 1) {
      const n = [0, i ? 1 : -1, 0], cap = points.map(p => mesh.v(p, n, ZONE.TRIM, .5));
      if (i) cap.reverse();
      const c = mesh.v([1.575, w * .001, height], n, ZONE.TRIM, .45);
      for (let j = 0; j < ring.length; j++) mesh.tri(c, cap.at(j - 1), cap[j]);
    }
    prev = ring;
  });
}

// Only the lateral faces of the powertrain cover and the neck over the
// diffuser are visible. Carry the rear pickups into that fixed structure,
// leaving the tunnels open on both sides of the rising floor.
function addRearCarrier(mesh) {
  const die = [
    // station, half width, belly, crown
    [ .302, .408, .151, .555], [ .480, .374, .144, .555],
    [ .675, .309, .128, .562], [ .854, .222, .114, .574],
    [ .968, .200, .106, .585], [1.036, .236, .102, .602],
    [1.166, .242, .109, .623], [1.390, .244, .114, .631],
    [1.575, .236, .117, .624], [1.736, .224, .142, .599],
    [1.845, .205, .197, .566], [1.936, .179, .260, .535],
    [2.033, .147, .319, .510], [2.078, .119, .343, .489],
  ];
  const cols = [1, 2, 3].map(k => pchipPts(die.map(r => [r[0], r[k]])));
  // The fixed carbon skin widens to the upper pick-ups, tucked under
  // the return on the removable cover. The sides of the gearbox remain
  // narrow below that shelf, clear of the floor tunnels.
  const seat = pchipPts([
    [ .923, .196], [1.042, .232], [1.118, .284], [1.171, .322],
    [1.229, .333], [1.275, .323], [1.343, .305], [1.431, .285],
    [1.533, .267], [1.605, .256], [1.720, .240], [1.839, .216],
    [1.898, .190], [1.971, .161],
  ]);
  const stations = [...linspace(.302, .86, 13), ...linspace(.909, 1.079, 7),
    ...linspace(1.106, 1.364, 13), ...linspace(1.398, 1.739, 11), ...linspace(1.764, 2.078, 14)];
  const rows = stations.map(s => {
    const [w, z, h] = cols.map(c => c.eval(s));
    const t = sstep5(.98, 1.114, s) * sstep5(1.956, 1.811, s);
    const y = lerp(w, seat.eval(s), t), top = h - .015 * t;
    const r = Math.min(.154 * (top - z), lerp(.032, .012, t));
    const side = [];
    const arc = (a, b, u, v, radius) => {
      for (const angle of linspace(a, b, 5)) side.push([s, u + radius * Math.cos(angle), v + radius * Math.sin(angle)]);
    };
    arc(-Math.PI * .5, 0, w - .031, z + .031, .031);
    for (const k of [0, .24, .5, .76, 1]) {
      side.push([s, lerp(w, y, sstep(0, 1, k)), lerp(z, top, .515 + k * .293)]);
    }
    arc(0, Math.PI * .5, y - r, top - r, r);
    return side.concat(side.slice().reverse().map(([u, v, h]) => [u, -v, h]));
  });
  emitStationLoft(mesh, rows, ZONE.TRIM, .42);
}

// The opening ahead of the rear wishbone is visible from above and
// behind (005, 008, 013 and the blue car). Its upper rim climbs onto
// the wheel tub. The passage upstream of that rim is inferred.
function bayGuide(mesh) {
  // Outlet from inboard to outboard, followed by the lower return.
  // Parameter, span, longitudinal position and height in mm.
  const mouth = [
    [0, 450, 1070, 432], [1, 457, 1075, 445], [2, 476, 1086, 453],
    [3, 508, 1100, 460], [4, 542, 1123.5, 471], [5, 568, 1150, 487],
    [6, 588, 1179, 508], [7, 611, 1194, 523], [8, 624, 1191, 505],
    [9, 622, 1174, 475], [10, 603, 1150, 452], [11, 576, 1130, 440],
    [12, 546, 1111, 429], [13, 509, 1089, 415], [14, 477, 1073, 409],
    [15, 457, 1067, 416],
  ];
  const rails = [2, 1, 3].map(k => {
    const knots = [...mouth, ...mouth, ...mouth].map((r, j) => [j - 16, r[k]]);
    return cubicPts(knots);
  });
  const section = t => rails.map(c => c.eval(t));
  const margin = [
    [0, 278.6, 1096, 483], [1, 310.1, 1142.2, 541], [2, 352, 1076, 559], [3, 446, 1008, 546],
    [4, 535, 1064, 546], [5, 575, 1113, 539], [6, 599, 1147, 552], [7, 623, 1199, 588],
    [8, 638, 1249.9, 536.0], [9, 643, 1190, 444], [10, 639, 1170, 365], [11, 600, 1150, 317.4],
    [12, 532, 1142, 310.96], [13, 437, 1127, 313], [14, 366, 1095, 334], [15, 299, 1056, 400],
  ];
  const tabs = [2, 1, 3].map(k => cubicPts([...margin, ...margin, ...margin].map((r, j) => [j - 16, r[k]])));
  const skin = (t, j) => {
    const p = section(t), a = t * (Math.PI / 8);
    const up = Math.sin(a), out = -Math.cos(a);
    const tube = [987 + 28 * out, 540 + 114 * out, 381 + 22 * out + 48 * up];
    const flange = tabs.map(c => c.eval(t));
    const flow = vNorm([1, -.01 - .21 * out, .60]);
    const dir = vNorm(vCross(flow, vSub(section(t - .001), section(t + .001))));
    const round = vAdd(p, vScale(dir, -2.6));
    if (j <= 0) {
      const k = j + 1;
      const c = vAdd(p, vScale(flow, -53));
      return linear(linear(tube, c, k), linear(c, p, k), k);
    }
    if (j <= 1) {
      const r = j * Math.PI * .5;
      return vAdd(round, vAdd(vScale(flow, 2.6 * Math.sin(r)), vScale(dir, 2.6 * Math.cos(r))));
    }
    const k = j - 1;
    const m = vAdd(round, vScale(flow, 2.6));
    const control = vAdd(m, vScale(dir, -vLen(vSub(flange, m)) * .28));
    const stride = linear(control, flange, .58);
    stride[0] = lerp(lerp(m[0], flange[0], .2), flange[0], sstep(.22, .82, up));
    const middle = linear(control, stride, k);
    return linear(linear(linear(m, control, k), middle, k), linear(middle, linear(stride, flange, k), k), k);
  };
  const rows = [-1, -.67, -.4, -.21, -.08, 0, .25, .5, .75, 1, 1.08, 1.22, 1.47, 1.74, 2];
  const sectionSurface = analyticSurface((t, k) => mm(skin((t + 16) % 16, k)), .0002, .0001);
  emitThickSurface(mesh, sectionSurface, linspace(0, 16, 41), rows, .00135,
    { zone: ZONE.CARBON, closed: true, mirror: false, ao: .64 });
}

// Small retainers on the inside wall of the rear cover. The stand-offs
// bridge the space between that removable skin and the powertrain cover.
function bayFasteners(mesh) {
  for (const [anchor, normal, depth] of [
    [[1206.1, 348.6, 578.7], [.288, .952, -.104], 21],
    [[1429.5, 293.2, 595.7], [.208, .972, -.105], 8.5],
    [[1554.8, 269.6, 604.1], [.171, .980, -.105], 9],
  ]) {
    const n = vNorm(normal), u = vNorm(vCross(n, [0, 0, 1])), v = vCross(n, u);
    const profile = [[1.92, -depth], [1.92, .32], [1.57, .64], [.73, .64], [.62, .19]];
    const rim = linspace(0, Math.PI * 2, 11).slice(0, -1).map(phi =>
      vAdd(vScale(u, Math.cos(phi)), vScale(v, Math.sin(phi))));
    const at = ([r, h], dr, dh, zone) => rim.map(t =>
      mesh.v(mm(vAdd(anchor, vAdd(vScale(n, h), vScale(t, r)))), vAdd(vScale(t, dh), vScale(n, -dr)), zone, .63));
    for (let j = 1; j < profile.length; j++) {
      const a = profile[j - 1], b = profile[j], z = j === 1 ? ZONE.METAL : ZONE.ALLOY;
      const row = p => at(p, b[0] - a[0], b[1] - a[1], z);
      const l = row(a), h = row(b);
      for (let k = 0; k < rim.length; k++) mesh.quad(l.at(k - 1), l[k], h[k], h.at(k - 1));
    }
    const cap = (p, dir) => {
      const r = at(p, -dir, 0, ZONE.TRIM);
      if (dir < 0) r.reverse();
      for (let k = 2; k < rim.length; k++) mesh.tri(r[0], r[k - 1], r[k]);
    };
    cap(profile[0], -1);
    cap(profile.at(-1), 1);
  }
}

// ---- Both sides -------------------------------------------------------------------------------------------------------
function onBothSides(mesh, right, left, build) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length, was = mesh.curPart;
  mesh.curPart = right;
  build(mesh);
  mesh.curPart = was;
  const v1 = mesh.vertexCount;
  mesh.mirrorRange(v0, i0);
  for (let k = v1; k < mesh.vertexCount; k++) if (mesh.part[k] === right) mesh.part[k] = left;
}

function addSuspension(mesh) {
  const P = PKG.PART;
  mesh.label('rearCarrier');
  addRearCarrier(mesh);
  const v = mesh.vertexCount, i = mesh.i.length;
  mesh.label('wheelDuct');
  bayGuide(mesh);
  mesh.mirrorRange(v, i);
  mesh.label('bayFasteners');
  const start = mesh.vertexCount, first = mesh.i.length;
  bayFasteners(mesh);
  mesh.mirrorRange(start, first);
  // Each front link turns about a different outboard point on the upright.
  mesh.label('frontUpper');
  onBothSides(mesh, P.SUSP_FR, P.SUSP_FL, addFrontUpper);
  mesh.label('frontLower');
  onBothSides(mesh, P.LOWER_FR, P.LOWER_FL, addFrontLower);
  mesh.label('trackRod');
  onBothSides(mesh, P.TRACK_ROD_FR, P.TRACK_ROD_FL, addTrackRod);
  mesh.label('frontPushRod');
  onBothSides(mesh, P.PUSH_ROD_FR, P.PUSH_ROD_FL, addFrontPushRod);
  mesh.label('rearCorner');
  onBothSides(mesh, P.SUSP_RR, P.SUSP_RL, addRearUpper);
  onBothSides(mesh, P.LOWER_RR, P.LOWER_RL, addRearLower);
  onBothSides(mesh, P.PUSH_ROD_RR, P.PUSH_ROD_RL, addRearPushRod);
  onBothSides(mesh, P.TOE_RR, P.TOE_RL, addRearToeLink);
  onBothSides(mesh, P.SHAFT_RR, P.SHAFT_RL, addRearShaft);
}

export { addSuspension };
