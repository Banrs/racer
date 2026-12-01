// Carbon floor and the short blades carried above the diffuser outlets.
import { ZONE } from '../../carslot.js';
import { SCALE_FROM_R57 } from './package.js';
import { clamp, cubicPts, emitWing, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { panelHeight } from './body.js';
import { DIFFUSER_SECTIONS, FLOOR_BLEEDS, FLOOR_SECTIONS, UPPER_BLADE } from './floorSections.js';

// Parameterise the transverse curves by physical distance. The centre plank,
// the top of each tunnel and its curling toe have very different rail spacings.
function sectionCurve(points, symmetric = false) {
  const arc = [0];
  for (let i = 1; i < points.length; i++) arc.push(arc[i - 1] + vLen(vSub(points[i], points[i - 1])));
  const distance = pchipPts(arc.map((length, i) => [i, length]));
  const xyz = points[0].map((_, k) => cubicPts(points.map((p, i) => [arc[i], p[k]]),
    symmetric ? (k === 1 ? 1 : 0) : null));
  return t => xyz.map(q => q.eval(distance.eval(t)));
}

const scale = SCALE_FROM_R57 / 1000;
// The tunnel entrances are square-shouldered arches that stay open on the tyre's side: 001 and 009 look through them from
// both ends. [station, 16 x (w, h)] in mm, with the lanes of the sections behind.
const ENTRANCE = [
  [-1.336, [0, 56, 91, 57, 136, 58.5, 340, 88, 410, 166, 495, 183, 525, 182.5, 548, 178, 562, 170, 573, 161, 581, 153, 586, 148, 587, 148, 588.5, 148.3, 591, 148.7, 593, 149]],
  [-1.200, [0, 56, 105, 57, 155, 59, 350, 87.5, 420, 163, 515, 179, 552, 177, 575, 169, 590, 155, 602, 139, 610, 125, 615, 118, 616, 118, 618, 118.5, 621, 119, 623, 119.5]],
  [-1.050, [0, 56, 120, 57, 178, 59, 360, 87, 428, 160, 530, 175.5, 572, 172, 600, 160, 620, 138, 638, 112, 652, 88, 660, 76, 661, 76.2, 664, 78, 668, 81, 671, 82]],
  [-0.890, [0, 56, 130, 57, 190, 59.5, 365, 87, 435, 158, 540, 172, 585, 168, 616, 155, 640, 132, 666, 101, 687, 71, 700, 56, 701, 56, 705, 59, 710, 64, 713, 65]],
];
// Behind them the inner shoulder dies away towards the older, rounder section.
const shoulder = (s, w, h) => h + .030 * (1 - sstep5(-.80, -.24, s)) * Math.max(0, Math.cos(clamp((w - .462) / .105, -1, 1) * Math.PI / 2)) ** 2;
const floor = [
  ...ENTRANCE.map(([s, p]) => [s, sectionCurve(Array.from({ length: 16 }, (_, i) => [s, p[2 * i] / 1000, p[2 * i + 1] / 1000]), true)]),
  ...FLOOR_SECTIONS.filter(([s]) => s * scale > -.80).map(([s, p]) => [
    s * scale, sectionCurve(Array.from({ length: 16 }, (_, i) => {
      const w = p[3 * i + 1] * scale;
      return [(s + p[3 * i]) * scale, w, shoulder(s * scale, w, p[3 * i + 2] * scale)];
    }), true),
  ]),
];
for (const [s, p] of DIFFUSER_SECTIONS) {
  floor.push([s / 1000, sectionCurve(p.map(([dx, w, h]) => [(s + dx) / 1000, w / 1000, h / 1000]), true)]);
}

function floorRail(lane) {
  const knots = floor.map(([s, section]) => [s, section(lane)]);
  return [0, 1, 2].map(k => pchipPts(knots.map(([s, p]) => [s, p[k]])));
}

function floorGauge(s, n) {
  // The die pairs the skins vertically at the front. In the rolled exit the
  // gauge follows the face through vertical and back inward at the free toe.
  const half = lerp(.0033 * SCALE_FROM_R57, .00155, sstep5(1.35, 2.32, s));
  return vScale(vLerp([0, 0, 1], n, sstep5(1.20, 1.59, s)), half);
}

const crest = floorRail(5), crestInner = floorRail(4.8), crestOuter = floorRail(5.2);
function floorCrest(s) {
  const mid = crest.map(r => r.eval(s));
  const ds = crest.map(r => r.deriv(s));
  const dw = crestOuter.map((r, k) => r.eval(s) - crestInner[k].eval(s));
  return vAdd(mid, floorGauge(s, vNorm(vCross(ds, dw))));
}

function addFloor(mesh) {
  const startV = mesh.vertexCount, startI = mesh.i.length;
  const subdivisions = 5, nq = 15 * subdivisions + 1;
  const stations = floor.map(([s]) => s);
  // Both sides of a bleed get their own boundary. Outside its span those two
  // boundaries coincide and the panel continues through at the same tangent.
  const courses = [{ s: stations[0] }];
  const split = [];
  for (let i = 1; i < stations.length; i++) {
    const a = stations[i - 1], b = stations[i];
    const count = Math.ceil((b - a) / (b > 1.25 ? .017 : .023));
    for (let k = 1; k < count; k++) {
      const s = lerp(a, b, k / count);
      if (FLOOR_BLEEDS.every(gap => Math.abs(gap.station - s) > gap.halfLength + .005)) courses.push({ s });
    }
    const gap = FLOOR_BLEEDS.find(g => Math.abs(g.station - b) < 1e-6);
    if (gap) {
      split.push(courses.length);
      courses.push({ s: b, gap, side: -1 }, { s: b, gap, side: 1 });
    } else courses.push({ s: b });
  }
  const ns = courses.length, mid = [], gauge = [], normal = [];
  const ids = [[], []];
  for (let j = 0; j < nq; j++) {
    const q = j / subdivisions, rail = floorRail(q);
    for (let i = 0; i < ns; i++) {
      const { s, gap, side } = courses[i];
      // Lens-shaped openings die out tangentially into material at both ends.
      let at = s;
      if (gap) {
        const v = clamp((q - gap.inner) / (gap.outer - gap.inner), 0, 1);
        at += side * gap.halfLength * (4 * v * (1 - v)) ** 1.35;
      }
      const p = rail.map(curve => curve.eval(at));
      // Beside the pod this is only the underside of the fitted floor panel.
      if (p[1] > .55 && p[0] > -.36 && p[0] < 1.19) {
        const top = panelHeight('c_under', p[0], Math.min(p[1], 1.0));
        if (top !== null) p[2] = Math.min(p[2], top - .012);
        if (p[0] > -.30 && p[0] < 1.1) p[1] = Math.min(p[1], 1.018);
      }
      mid[i * nq + j] = p;
    }
  }

  function tangents(i, j) {
    let left = Math.max(0, i - 1), right = Math.min(ns - 1, i + 1);
    const transverse = row => vSub(mid[row * nq + Math.min(nq - 1, j + 1)], mid[row * nq + Math.max(0, j - 1)]);
    let dw = transverse(i);
    const { gap, side } = courses[i];
    if (gap) {
      if (j > gap.inner * subdivisions && j < gap.outer * subdivisions) {
        // Evaluate the mould derivative on the material side of each open lip.
        if (side < 0) right = i; else left = i;
      } else {
        // Outside the aperture the two courses share one tangent plane. This
        // joins the upper and lower skins exactly even at the last open cell.
        const other = i - side;
        left = Math.min(i, other) - 1; right = Math.max(i, other) + 1;
        dw = vLerp(dw, transverse(other), .5);
      }
    }
    return [vSub(mid[right * nq + j], mid[left * nq + j]), dw];
  }
  for (let i = 0; i < ns; i++) for (let j = 0; j < nq; j++) {
    const id = i * nq + j;
    let n = vNorm(vCross(...tangents(i, j)));
    if (!j) n = vNorm([n[0], 0, n[2]]);
    const g = floorGauge(courses[i].s, n);
    normal[id] = n;
    gauge[id] = g;
    ids[0][id] = mesh.v(vAdd(mid[id], g), n, ZONE.CARBON, .85);
    ids[1][id] = mesh.v(vSub(mid[id], g), vScale(n, -1), ZONE.CARBON, .76);
  }
  for (let i = 0; i < ns - 1; i++) {
    if (split.includes(i)) continue;
    for (let j = 0; j < nq - 1; j++) {
      const a = i * nq + j, b = a + nq;
      mesh.quad(ids[0][a], ids[0][b], ids[0][b + 1], ids[0][a + 1]);
      mesh.quad(ids[1][a + 1], ids[1][b + 1], ids[1][b], ids[1][a]);
    }
  }
  function lip(boundary, opposite = 0) {
    let previous;
    for (let k = 0; k < boundary.length; k++) {
      const id = boundary[k], n = normal[id], g = gauge[id];
      const tangent = vSub(mid[boundary[Math.min(boundary.length - 1, k + 1)]], mid[boundary[Math.max(k - 1, 0)]]);
      const out = vNorm(vCross(tangent, n)), arc = [];
      const radius = Math.min(.75 * vLen(g), opposite ? .47 * vLen(vSub(mid[id + opposite], mid[id])) : Infinity);
      for (let a = 0; a <= 4; a++) {
        const angle = a * Math.PI / 4, c = Math.cos(angle), d = Math.sin(angle);
        arc.push(mesh.v(vAdd(vAdd(mid[id], vScale(g, c)), vScale(out, radius * d)),
          vNorm(vAdd(vScale(n, .75 * c), vScale(out, d))), ZONE.CARBON, .84));
      }
      if (previous) for (let a = 0; a < 4; a++) mesh.quad(previous[a], previous[a + 1], arc[a + 1], arc[a]);
      previous = arc;
    }
  }
  const rowRange = (i, lo, hi) => Array.from({ length: hi - lo + 1 }, (_, k) => i * nq + lo + k);
  lip(rowRange(0, 0, nq - 1).reverse());
  lip(rowRange(ns - 1, 0, nq - 1));
  // Coincident course-end vertices share the same toe. Omit the repeated
  // point so the edge normal there sees a full longitudinal tangent.
  lip(courses.map((_, i) => (i + 1) * nq - 1).filter((_, i) => !split.includes(i)).reverse());
  for (const i of split) {
    const { inner, outer } = courses[i].gap;
    const lo = Math.round(inner * subdivisions), hi = Math.round(outer * subdivisions);
    lip(rowRange(i, lo, hi), nq);
    lip(rowRange(i + 1, lo, hi).reverse(), -nq);
  }
  mesh.mirrorRange(startV, startI);
  addUpperBlade(mesh);
  addTunnelFence(mesh);
}

// The fence that splits each tunnel entrance and the low dished foil between it and the centre body. 009 sees both through
// the tunnel, 001 their front, 003 their feet under the plate.
function addTunnelFence(mesh) {
  const lanes = linspace(3, 11, 33).map(floorRail);
  const roof = (s, w) => {
    const pts = lanes.map(r => [r[1].eval(s), r[2].eval(s)]);
    for (let i = 1; i < pts.length; i++) if (pts[i - 1][0] <= w && pts[i][0] >= w) {
      return lerp(pts[i - 1][1], pts[i][1], (w - pts[i - 1][0]) / Math.max(1e-9, pts[i][0] - pts[i - 1][0]));
    }
    return pts[pts.length - 1][1];
  };
  const plan = pchipPts([[-.745, .6265], [-.665, .6130], [-.600, .5925], [-.520, .5650], [-.420, .5400], [-.300, .5240], [-.200, .5180], [-.120, .5180]]);
  const foot = pchipPts([[-.745, .0600], [-.735, .0430], [-.690, .0330], [-.640, .0255], [-.610, .0205], [-.560, .0200], [-.40, .0200], [-.120, .0300]]);
  const thick = .0052;
  const ss = [-.745, -.744, -.7415, -.735, ...linspace(-.725, -.58, 12), ...linspace(-.555, -.145, 12), -.130, -.123, -.120];
  emitWing(mesh, ss.map(s => {
    const w = plan.eval(s), d = plan.deriv(s), l = Math.hypot(1, d), n = [-d / l, 1 / l];
    const end = Math.min(s + .745, -.120 - s), k = Math.max(.08, Math.sqrt(1 - Math.max(0, 1 - end / .006) ** 2)) * thick / 2;
    const top = roof(s, w) + .0004, low = foot.eval(s) + .012 * (1 - Math.min(1, end / .012)) ** 2;
    const point = (h, side) => {
      const x = (h - low) / (top - low), bulge = .006 * Math.sin(Math.PI * clamp(x, 0, 1));
      return [s + n[0] * (side * k + bulge), w + n[1] * (side * k + bulge), h];
    };
    const up = linspace(0, 1, 9).slice(1);
    const ring = [point(low, 0), ...[.35, .8].map((q, i) => point(low + [.0004, .0014][i], q)), ...up.map(x => point(lerp(low + .0026, top, x), 1)),
      ...up.slice().reverse().map(x => point(lerp(low + .0026, top, x), -1)), ...[.8, .35].map((q, i) => point(low + [.0014, .0004][i], -q))];
    return { ring, te: ring[0], le: ring[10] };
  }), { zone: ZONE.CARBON, ao: .6 });

  const lead = pchipPts([[0, -.780], [.5, -.725], [1, -.640]]), trail = pchipPts([[0, -.400], [.5, -.345], [1, -.300]]);
  const leadH = pchipPts([[0, .0900], [.14, .0710], [.4, .0625], [1, .0530]]), trailH = pchipPts([[0, .0900], [.14, .0680], [.32, .0520], [.6, .0400], [1, .0340]]);
  emitWing(mesh, [0, .05, .1, .15, .22, .35, .5, .65, .8, .92, 1].map(t => {
    const a = lead.eval(t), b = trail.eval(t), N = 18;
    const at = (x, y) => {
      const s = lerp(a, b, x), outer = plan.eval(clamp(s, -.744, -.121)) - .0005;
      const camber = lerp(leadH.eval(t), trailH.eval(t), x) - .016 * (4 * x * (1 - x)) * lerp(.7, 1, t);
      return [s, lerp(.330, outer, t), camber + y * .0030 * Math.min(1, Math.sqrt(Math.sin(Math.PI * clamp(x, 0, 1)) * 2.2))];
    };
    const xs = Array.from({ length: N + 1 }, (_, i) => .5 - .5 * Math.cos(Math.PI * i / N));
    const ring = [...xs.map(x => at(x, 1)), ...xs.slice(1, -1).reverse().map(x => at(x, -1))];
    return { ring, le: ring[0], te: ring[N] };
  }), { zone: ZONE.CARBON, ao: .6, capStart: false, capEnd: false });
}

function addUpperBlade(mesh) {
  const startV = mesh.vertexCount, startI = mesh.i.length;
  // The two edge rails turn continuously up the inboard mounting web. Out
  // at the wheel, the last few millimetres round over in plan and in section.
  const rows = UPPER_BLADE.map(row => row.map(q => q / 1000));
  const le = sectionCurve(rows.map(r => r.slice(0, 3))), te = sectionCurve(rows.map(r => r.slice(3)));
  const width = rows.length - 1;
  const at = (span, chord, half) => {
    const r = .13, edge = Math.max(0, 1 - Math.min(chord, 1 - chord) / r);
    const round = .12 * (1 - Math.sqrt(Math.max(0, 1 - edge * edge)));
    const t = clamp(span, 0, 1) * (width - round);
    const a = le(t), b = te(t);
    const x = clamp(chord, 0, 1);
    const spanT = vAdd(vSub(le(Math.min(width, t + .003)), le(Math.max(0, t - .003))),
      vSub(te(Math.min(width, t + .003)), te(Math.max(0, t - .003))));
    const n = vNorm(vCross(vSub(b, a), spanT));
    const nose = Math.sqrt(Math.max(0, x)) * (1 - x);
    const camber = .0027 * 4 * x * (1 - x);
    return vAdd(vLerp(a, b, x), vScale(n, camber + half * (.0062 * nose + .001 * x)));
  };
  const span = linspace(0, 1, 91), chord = linspace(0, Math.PI, 21).map(x => .5 * (1 - Math.cos(x)));
  // TE upper -> rolled LE -> TE lower. Keep the fine trailing edge and tip
  // separate from the face normals.
  const shell = span.map(t => [...chord.slice().reverse().map(c => at(t, c, 1)), ...chord.slice(1).map(c => at(t, c, -1))]);
  const nr = shell[0].length;
  for (let i = 0; i < span.length; i++) for (let j = 0; j < nr; j++) {
    const ds = vSub(shell[Math.min(span.length - 1, i + 1)][j], shell[Math.max(0, i - 1)][j]);
    const dc = vSub(shell[i][Math.min(nr - 1, j + 1)], shell[i][Math.max(0, j - 1)]);
    mesh.v(shell[i][j], vNorm(vCross(ds, dc)), ZONE.CARBON, .89);
  }
  for (let i = 0; i < span.length - 1; i++) for (let j = 0; j < nr - 1; j++) {
    const a = startV + i * nr + j;
    mesh.quad(a, a + nr, a + nr + 1, a + 1);
  }
  for (let i = 0; i < span.length - 1; i++) {
    const a = shell[i], b = shell[i + 1], n = vNorm(vCross(vSub(b[0], a[0]), vSub(a[0], a[nr - 1])));
    mesh.quad(...[a[0], a[nr - 1], b[nr - 1], b[0]].map(p => mesh.v(p, n, ZONE.CARBON, .82)));
  }
  for (const i of [0, span.length - 1]) {
    const row = shell[i], sign = i ? 1 : -1, neighbour = shell[i - sign];
    for (let j = 0; j < chord.length - 1; j++) {
      const n = vNorm(vSub(row[j], neighbour[j]));
      const ids = [row[j], row[j + 1], row[nr - 2 - j], row[nr - 1 - j]].map(p => mesh.v(p, n, ZONE.CARBON, .82));
      mesh.quad(...(i ? ids : ids.reverse()));
    }
  }
  mesh.mirrorRange(startV, startI);
}

export { addFloor, floorCrest };
