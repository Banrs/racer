// Carbon floor and the short blades carried above the diffuser outlets.
import { ZONE } from '../../carslot.js';
import { SCALE_FROM_R57 } from './package.js';
import { clamp, cubicPts, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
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
const floor = FLOOR_SECTIONS.map(([s, p]) => [
  s * scale, sectionCurve(Array.from({ length: 16 }, (_, i) =>
    [(s + p[3 * i]) * scale, p[3 * i + 1] * scale, p[3 * i + 2] * scale]), true),
]);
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
      mid[i * nq + j] = rail.map(curve => curve.eval(at));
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
