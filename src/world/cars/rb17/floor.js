// Carbon floor and the short blades carried above the diffuser outlets.
import { ZONE } from '../../carslot.js';
import { BicubicSurface, vDot, clamp, cubicPts, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub, bisector, chordLengths } from './cad.js';
import { cheekFoot, sillFoot, sillStations } from './sidepod.js';
import { carbonPlate, vaneWidth } from './sideCarbon.js';
import { FLOOR_BREAKS, FLOOR_CAGE, FLOOR_BLEEDS, UPPER_BLADE } from './floorSections.js';

// Parameterise the transverse curves by physical distance. The centre plank,
// the top of each tunnel and its curling toe have very different rail spacings.
function sectionCurve(points, symmetric = false) {
  const arc = chordLengths(points);
  const distance = pchipPts(arc.map((length, i) => [i, length]));
  const xyz = points[0].map((_, k) => cubicPts(points.map((p, i) => [arc[i], p[k]]),
    symmetric ? (k === 1 ? 1 : 0) : null));
  return t => xyz.map(q => q.eval(distance.eval(t)));
}

// A tensor product surface lets the width, crown and fall change continuously
// together. Keep the first derivative square to the centreline. Extrapolate
// one control at the free edge so both the point and tangent are specified.
const breaks = FLOOR_BREAKS.map(s => s / 1000);
const ku = [...Array(3).fill(breaks[0]), ...breaks, ...Array(3).fill(breaks.at(-1))];
const rows = FLOOR_CAGE.map(([row, sweep], i) => {
  const s = (ku[i + 1] + ku[i + 2] + ku[i + 3]) / 3;
  const pts = Array.from({ length: 16 }, (_, j) =>
    [s + (sweep?.[j] || 0) / 1000, row[j * 2] / 1000, row[j * 2 + 1] / 1000]);
  const [x, w, h] = pts[1];
  return [[x, -w, h], ...pts, vLerp(pts[14], pts[15], 2)];
});
const die = new BicubicSurface({ ku, kv: linspace(-3, 18, 22), points: new Float64Array(rows.flat(2)) });

// The fin, beam, rear brace and floor all read the same mould.
function floorRail(q) {
  return [0, 1, 2].map(k => ({
    eval: s => die.frame(s, q).p[k],
    deriv: s => die.frame(s, q).su[k],
  }));
}

const frontGauge = .003264; // Thickness of the front floor in metres.
const halfGauge = s => lerp(frontGauge, .00155, sstep5(1.35, 2.32, s));
// On the rising inboard ramp a vertical gauge would place the tub through
// the tunnel. Intersect the actual offset skin, also solving for the sweep
// of the diffuser. The inboard width increases monotonically to the crown.
function floorHeight(s, w, side = 1) {
  const x = clamp(s, breaks[0], breaks.at(-1)), y = Math.abs(w);
  let u = x, v = 5 * y / die.frame(u, 5).p[1], h;
  for (let i = 0; i < 8; i++) {
    const { p, n, su, sv } = die.frame(u, v);
    const g = side * halfGauge(u);
    h = p[2] + g * n[2];
    const a = x - p[0] - g * n[0], b = y - p[1] - g * n[1];
    if (Math.abs(a) + Math.abs(b) < 1e-7) break;
    const det = su[0] * sv[1] - su[1] * sv[0];
    u = clamp(u + (a * sv[1] - b * sv[0]) / det, breaks[0], breaks.at(-1));
    v = clamp(v + (b * su[0] - a * su[1]) / det, 0, 7.2);
  }
  return h;
}

// The transverse panel ends at the back of the sill. Its inboard corner
// sweeps into the outside wall of the diffuser, leaving a real cutout ahead
// of the tyre. The sill stations constrain only the last edge of this panel.
const sillA = sillStations[0], sillB = sillStations.at(-1);
const corner = 1.228;
const frontLip = cubicPts([[-1.336, .593], [-1.20, .608], [-1.11, .620], [-1.045, .635]]);
const ledgeHeight = cubicPts([[-1.336, .002], [-1.10, .0026], [-.965, .007], [-.825, .012],
  [-.710, .014], [-.585, .024], [-.455, .043], [sillA, sillFoot(sillA)[2] - frontGauge - die.frame(sillA, 15).p[2]]]);
function ledge(s, t) {
  const end = sillFoot(clamp(s, sillA, sillB));
  const shift = sstep5(.92, sillB, s) * (corner - sillB);
  const u = s + shift * (1 - Math.sqrt(1 - Math.max(0, 1 - t / .24) ** 2));
  const { p, sv } = die.frame(u, 15);
  const h = s < sillA ? p[2] + ledgeHeight.eval(s) : end[2] - frontGauge;
  // Follow the inside skin of the vane, then roll onto the sill shoe.
  const join = vaneWidth(s, h) - lerp(.0059, .00425, sstep5(-.83, -.592, s));
  const rail = lerp(frontLip.eval(s), join, sstep5(-1.33, -1.289, s));
  const w = s < sillA ? rail - (vaneWidth(sillA, sillFoot(sillA)[2] - frontGauge) - .00425
    - sillFoot(sillA)[1]) * Math.max(0, 1 + (s - sillA) / .063) ** 2 : end[1];
  // The ledge narrows where the wheelhouse turns into the vane.
  // Carry the crossfall to the landing as the available run contracts,
  // so the offset underside cannot curl back underneath itself.
  const slope = sv[2] / sv[1] * (w - p[1]);
  const lift = s < sillA ? sstep5(.004, .023, w - p[1]) : 1;
  const rise = lerp(slope, h - p[2], lift);
  return [u, lerp(p[1], w, t), p[2] + rise * t * t * (3 - 2 * t)
    + slope * t * (1 - t) * (1 - t - t * (1 - lift))];
}

function slotCut(q, gap) {
  const t = clamp((q - gap.inner) / (gap.outer - gap.inner), 0, 1);
  const end = Math.max(0, 1 - Math.min(t, 1 - t) / .225);
  return gap.halfLength * Math.sqrt(1 - end * end);
}

// Distribute sections by distance and actual turning of the surface across
// the car. A thin, straight strip does not need the fan of a tight radius.
function sections(s, gap) {
  const steps = 150, density = [0];
  let a = die.frame(s, 0);
  for (let i = 1; i <= steps; i++) {
    const b = die.frame(s, i / 10);
    const chord = vSub(b.p, a.p), turn = vSub(b.n, a.n);
    const need = Math.max(vLen(chord) / .054, vLen(turn) / .165,
      Math.sqrt(Math.abs(vDot(turn, chord)) / (8 * .00021)));
    density.push(density[i - 1] + need);
    a = b;
  }
  const at = x => {
    let i = 0;
    while (i + 2 < density.length && density[i + 1] < x) i++;
    return (i + (x - density[i]) / (density[i + 1] - density[i])) / 10;
  };
  const knots = gap ? [0, gap.inner, gap.outer, 15] : [0, 15];
  const out = [0];
  for (let i = 1; i < knots.length; i++) {
    const u = density[Math.round(knots[i - 1] * 10)], v = density[Math.round(knots[i] * 10)];
    const n = Math.ceil(v - u);
    for (let j = 1; j < n; j++) out.push(at(lerp(u, v, j / n)));
    out.push(knots[i]);
  }
  return out;
}

function addFloor(mesh) {
  const startV = mesh.vertexCount, startI = mesh.i.length;
  const point = (p, n, g) => ({
    p, n, g,
    a: mesh.v(vAdd(p, g), n, ZONE.CARBON, .85),
    b: mesh.v(vSub(p, g), vScale(n, -1), ZONE.CARBON, .76),
  });
  function bridge(left, right) {
    let i = 0, j = 0;
    const tri = (a, b, c) => {
      mesh.tri(a.a, b.a, c.a);
      mesh.tri(c.b, b.b, a.b);
    };
    while (i + 1 < left.length || j + 1 < right.length) {
      const a = left[i], b = right[j], c = left[i + 1], d = right[j + 1];
      if (!d || (c && vLen(vSub(c.p, b.p)) < vLen(vSub(a.p, d.p)))) {
        tri(a, b, c);
        i++;
      } else {
        tri(a, b, d);
        j++;
      }
    }
  }

  const apertures = [];
  const stations = [breaks[0]];
  const run = (s, count) => stations.push(...linspace(stations.at(-1), s, count + 1).slice(1));
  run(-1.20, 6);
  run(-1.045, 5);
  run(-.745, 12);
  run(-.445, 8);
  run(.92, 25);
  run(1.15, 6);
  run(corner, 4);
  run(1.355, 12);
  run(1.46, 7);
  run(1.95, 20);
  run(2.051, 3);
  run(FLOOR_BLEEDS[0].station, 1);
  run(2.117, 1);
  run(2.202, 3);
  run(FLOOR_BLEEDS[1].station, 1);
  run(2.257, 1);
  run(breaks.at(-1), 5);
  const core = [];
  let prev, first;
  for (const s of stations) {
    const gap = FLOOR_BLEEDS.find(g => Math.abs(g.station - s) < 1e-6);
    const qs = sections(s, gap);
    const sample = (q, sign) => {
      const station = gap ? s + sign * slotCut(q, gap) : s;
      const { p, n } = die.frame(station, q);
      return point(p, n, vScale(n, halfGauge(station)));
    };
    const row = qs.map(q => sample(q, -1));
    if (prev) bridge(prev, row); else first = row;
    core.push(row.at(-1));
    if (gap) {
      const lo = qs.indexOf(gap.inner), hi = qs.indexOf(gap.outer);
      const other = row.map((p, j) => j > lo && j < hi ? sample(qs[j], 1) : p);
      apertures.push([...row.slice(lo, hi + 1), ...other.slice(lo + 1, hi).reverse()]);
      prev = other;
    } else prev = row;
  }

  const edge = stations.indexOf(corner);
  const shelf = [core.slice(0, edge + 1)];
  const inner = stations.slice(0, edge + 1).map(s => s - (corner - sillB) * sstep5(.92, corner, s));
  const outer = [...linspace(breaks[0], -1.045, 12), ...linspace(-1.045, sillA, 30).slice(1, -1), ...sillStations];
  for (const t of [.017, .064, .138, .23, .36, .5, .64, .77, .89, 1]) {
    const along = t === 1 ? outer : inner;
    const strip = along.map(s => {
      const p = ledge(s, t);
      const ds = vSub(ledge(Math.min(s + .0001, sillB), t), ledge(Math.max(s - .0001, breaks[0]), t));
      const dt = vSub(ledge(s, Math.min(1, t + .0001)), ledge(s, t - .0001));
      const n = vNorm(vCross(ds, dt));
      const g = vScale(vLerp(n, [0, 0, 1], sstep5(-.85, -.54, s) * sstep5(.5, 1, t)), frontGauge);
      return point(p, n, g);
    });
    bridge(strip, shelf.at(-1));
    shelf.push(strip);
  }

  function lip(boundary, closed = false) {
    const count = boundary.length;
    const along = k => boundary[closed ? (k + count) % count : clamp(k, 0, count - 1)].p;
    let first, previous;
    const link = (a, b) => {
      for (let j = 0; j < 4; j++) mesh.quad(a[j], a[j + 1], b[j + 1], b[j]);
    };
    for (let k = 0; k < count; k++) {
      const { p, n, g, a, b } = boundary[k];
      const tangent = bisector(along(k - 1), p, along(k + 1));
      const outward = vCross(tangent, n);
      if (!closed && (k === 0 || k === count - 1)) outward[1] = 0;
      const out = vNorm(outward), arc = [a];
      const radius = .75 * vLen(g);
      for (let j = 1; j < 4; j++) {
        const angle = j * Math.PI / 4, c = Math.cos(angle), d = Math.sin(angle);
        arc.push(mesh.v(vAdd(vAdd(p, vScale(g, c)), vScale(out, radius * d)),
          vNorm(vAdd(vScale(n, .75 * c), vScale(out, d))), ZONE.CARBON, .84));
      }
      arc.push(b);
      if (previous) link(previous, arc); else first = arc;
      previous = arc;
    }
    if (closed) link(previous, first);
  }
  lip([...prev.slice(0, -1), ...core.slice(edge).reverse(), ...shelf.slice(1, -1).map(a => a.at(-1)),
    ...shelf.at(-1).slice().reverse(), ...shelf.slice(1, -1).map(a => a[0]).reverse(), ...first.slice().reverse()]);
  for (const loop of apertures) lip(loop, true);
  mesh.mirrorRange(startV, startI);
  // Narrow webs across the openings, seated inside the die at either end.
  // Their height and skew both follow the local rise of the diffuser.
  for (const gap of FLOOR_BLEEDS) for (const q of gap.ribs) {
    const left = floorRail(q - .1), right = floorRail(q + .1);
    const delta = right.map((r, k) => r.eval(gap.station) - left[k].eval(gap.station));
    const half = .1 * .007 / vLen(delta), run = slotCut(q, gap) + .006;
    const web = linspace(-half, half, 4).map(d => {
      const rail = floorRail(q + d);
      return linspace(-run, run, 7).map(x => rail.map(r => r.eval(gap.station + x)));
    });
    carbonPlate(mesh, web, { half: .0014 });
  }
  mesh.label('upperBlade');
  addUpperBlade(mesh);
  mesh.label('tunnelFence');
  addTunnelFence(mesh);
  mesh.label('tunnelReturn');
  addTunnelReturn(mesh);
}

// The dark wall visible through the side intake is the return of the
// forward carbon panel. It rounds over the crown of the tunnel below it.
function addTunnelReturn(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  // Walk the top edge of the tunnel. The line turns nearly ninety
  // degrees into the sill, so carry the local tangent frame with it.
  const row = cheekFoot.map(({ p, n }, i) => {
    const a = cheekFoot[Math.max(i - 1, 0)].p;
    const b = cheekFoot[Math.min(i + 1, cheekFoot.length - 1)].p;
    const along = vAdd(vNorm(vSub(p, a)), vNorm(vSub(b, p)));
    const around = vNorm(vCross(n, along));
    const w = p[1], t = sstep5(.545, .933, w);
    const s = p[0] - t * .017;
    // Land inside the laminate on the changing section of the tunnel.
    const course = w - lerp(.036, .012, t);
    let l = 3, r = 16;
    const seat = q => q > 15 ? ledge(s, q - 15) : die.frame(s, q).p;
    for (let k = 0; k < 19; k++) {
      const q = (l + r) / 2;
      if (seat(q)[1] < course) l = q; else r = q;
    }
    const end = seat((l + r) / 2);
    const d = vLen(vSub(p, end));
    const h = vAdd(p, vScale(around, d * lerp(.47, .31, t)));
    const j = vAdd(end, vScale([-.028 * t, lerp(.36, .012, t), .33], d));
    return linspace(0, 1, 9).map(t => {
      const q = 1 - t;
      return p.map((x, k) => q ** 3 * x + 3 * t * q * (q * h[k] + t * j[k]) + t ** 3 * end[k]);
    });
  });
  let prev;
  for (let i = 0; i < row.length; i++) {
    const a = row[Math.max(i - 1, 0)], b = row[Math.min(i + 1, row.length - 1)];
    const ids = row[i].map((p, k, r) => {
      const along = vAdd(vNorm(vSub(p, a[k])), vNorm(vSub(b[k], p)));
      const cross = vSub(r[Math.min(k + 1, r.length - 1)], r[Math.max(0, k - 1)]);
      const n = k ? vNorm(vCross(along, cross)) : cheekFoot[i].n;
      return mesh.v(p, n, ZONE.CARBON, lerp(1, .64, k / (r.length - 1)));
    });
    if (prev) for (let j = 1; j < ids.length; j++) mesh.quad(prev[j - 1], ids[j - 1], ids[j], prev[j]);
    prev = ids;
  }
  mesh.mirrorRange(v0, i0);
}

// The fence that splits each tunnel entrance and the low dished foil between it and the centre body. 009 sees both through
// the tunnel, 001 their front, 003 their feet under the plate.
function addTunnelFence(mesh) {
  const lanes = linspace(2, 11, 46).map(floorRail);
  const roof = (s, w) => {
    let a;
    for (const r of lanes) {
      const b = [r[1].eval(s), r[2].eval(s)];
      if (a && a[0] <= w && w <= b[0]) return lerp(a[1], b[1], (w - a[0]) / (b[0] - a[0]));
      a = b;
    }
    return a[1];
  };
  const plan = pchipPts([[-.745, .6265], [-.665, .6130], [-.600, .5925], [-.520, .5650], [-.420, .5400], [-.300, .5240], [-.200, .5180], [-.120, .5180]]);
  const foot = pchipPts([[-.745, .0640], [-.735, .0430], [-.690, .0330], [-.640, .0255], [-.610, .0205], [-.560, .0200], [-.40, .0200], [-.120, .0300]]);
  const width = (s, h) => {
    const w = plan.eval(s), low = foot.eval(s);
    const t = clamp((h - low) / (roof(s, w) - low), 0, 1);
    return w + .006 * Math.sin(Math.PI * t);
  };
  const ss = [-.745, -.742, -.737, -.730, ...linspace(-.722, -.570, 9), ...linspace(-.544, -.136, 13), -.128, -.123, -.120];
  const fence = ss.map(s => {
    const top = roof(s, plan.eval(s)), low = foot.eval(s) + .009 * sstep5(-.136, -.120, s);
    return linspace(low, top, 7).map(h => [s, width(s, h), h]);
  });
  carbonPlate(mesh, fence, { half: .0025, ao: .65 });

  // The little dished plane sits between the inner ramp and the splitter.
  // The camber fades into the ramp and the other tip follows the actual
  // bulge of the wall. Carry both skins round its swept, free leading edge.
  const lead = pchipPts([[0, -.780], [.5, -.725], [1, -.640]]), trail = pchipPts([[0, -.400], [.5, -.345], [1, -.300]]);
  const leadH = pchipPts([[0, .0900], [.14, .0710], [.4, .0625], [1, .0530]]), trailH = pchipPts([[0, .0900], [.14, .0680], [.32, .0520], [.6, .0400], [1, .0340]]);
  const foil = linspace(0, 1, 13).map(t => {
    const a = lead.eval(t), b = trail.eval(t);
    return linspace(0, 1, 11).map(x => {
      const s = lerp(a, b, x), r = sstep5(0, .23, t);
      const camber = lerp(leadH.eval(t), trailH.eval(t), x) - .016 * (4 * x * (1 - x)) * lerp(.7, 1, t);
      const h = lerp(roof(s, .330) - .0014, camber, r);
      const w = lerp(.330, width(clamp(s, -.745, -.120), h), t);
      return [s, w, h];
    });
  });
  carbonPlate(mesh, foil, { half: (_, _i, j) => .00215 + .0008 * Math.sin(Math.PI * j / 10), ao: .68 });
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
  const span = linspace(0, 1, 48), chord = linspace(0, Math.PI, 12).map(x => .5 * (1 - Math.cos(x)));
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

  // Short brace just inside the outer tip, visible from low behind.
  const seat = floorRail(6.89);
  const web = linspace(0, 1, 7).map(t => {
    const base = seat.map(r => r.eval(lerp(2.343, 2.358, t)));
    const top = at(.928, lerp(.05, .355, t), -.42);
    return linspace(0, 1, 5).map(a => vLerp(base, top, a));
  });
  carbonPlate(mesh, web, { half: .0019 });
}

export { addFloor, floorRail, floorHeight };
