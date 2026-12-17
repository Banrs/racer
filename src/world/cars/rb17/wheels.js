// Carbon wheels, Michelin competition slicks, ventilated carbon-carbon brakes,
// 6-piston monoblock calipers, wheel uprights, and spun carbon wheelhouse liners for Red Bull RB17.
// Authoring Car Frame: [s, w, h] in metres (s = aft, w = right, h = up) -> MODEL [x = w, y = h, z = s].
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, analyticSurface, emitRevolve, emitSweep, emitThickSurface, linspace, pchipPts, cubicPts, CubicSpline1D, CarMesh, bisector, chordLengths } from './cad.js';
import { panelFrame } from './body.js';
import { PKG, SUSP_PTS } from './package.js';

// Wheel profiles run counterclockwise in [axial distance, radius].
// Average *unit* tangents so uneven station spacing does not pull the
// normal off a tyre shoulder. Spoke and rim intersections supply tangents.
function wheelNormal(prev, p, next) {
  let nr = 0, na = 0;
  function add(a, b) {
    const dr = b.r - a.r, da = b.a - a.a, length = Math.hypot(dr, da);
    if (length > 1e-9) { nr -= da / length; na += dr / length; }
  }
  if (prev) add(prev, p);
  if (next) add(p, next);
  const length = Math.hypot(nr, na) || 1;
  return [p.nr ?? nr / length, p.na ?? na / length];
}

function revolveW(mesh, center, profile, segments, opts) {
  emitRevolve(mesh, center, 'w', profile, segments,
    { zone: ZONE.ALLOY, closedProfile: false, meridian: wheelNormal, ccw: true, ...opts });
}

const CALIPER_EARS = [.22, .78];

// Brake hardware is built per upright and mirrored with its assembly.
function emitSolidSweep(mesh, spine, section, opts) {
  emitSweep(mesh, spine, section, { tapered: true, mirror: false, capShade: .9, ...opts });
}

// Rectangular bridge ribs in the caliper frame.
function emitBox(mesh, center, axisU, axisV, hu, hv, hw, zone, ao = 0.75, part = mesh.curPart) {
  const U = vNorm(axisU);
  const V = vNorm(vSub(axisV, vScale(U, vDot(axisV, U))));
  const W = vNorm(vCross(U, V));
  const pt = (su, sv, sw) => [
    center[0] + U[0] * (su * hu) + V[0] * (sv * hv) + W[0] * (sw * hw),
    center[1] + U[1] * (su * hu) + V[1] * (sv * hv) + W[1] * (sw * hw),
    center[2] + U[2] * (su * hu) + V[2] * (sv * hv) + W[2] * (sw * hw),
  ];
  const face = (c0, c1, c2, c3, nrm, faceAo) => {
    const a = mesh.v(c0, nrm, zone, faceAo, 0, 0, part);
    const b = mesh.v(c1, nrm, zone, faceAo, 1, 0, part);
    const c = mesh.v(c2, nrm, zone, faceAo, 1, 1, part);
    const d = mesh.v(c3, nrm, zone, faceAo, 0, 1, part);
    mesh.quad(a, b, c, d);
  };
  face(pt(1, -1, -1), pt(1, 1, -1), pt(1, 1, 1), pt(1, -1, 1), U, ao);
  face(pt(-1, 1, -1), pt(-1, -1, -1), pt(-1, -1, 1), pt(-1, 1, 1), vScale(U, -1), ao * 0.9);
  face(pt(1, 1, -1), pt(-1, 1, -1), pt(-1, 1, 1), pt(1, 1, 1), V, ao * 1.05);
  face(pt(-1, -1, -1), pt(1, -1, -1), pt(1, -1, 1), pt(-1, -1, 1), vScale(V, -1), ao * 0.85);
  face(pt(-1, -1, 1), pt(1, -1, 1), pt(1, 1, 1), pt(-1, 1, 1), W, ao);
  face(pt(1, -1, -1), pt(-1, -1, -1), pt(-1, 1, -1), pt(1, 1, -1), vScale(W, -1), ao * 0.8);
}

// ---- Rolling components ----

// Outside bead to crown in the uncambered axial/radial plane, then back to the inner bead.
// Keep the mould lines on the outboard wall. The working band has a shallow crown
// before turning down over the shoulder to the widest point of the casing.
// Guide pairs are [half width, radius] in the wheel's local frame.
function buildTyreProfile(spec, isRear) {
  const { radius: R, sectionHalfW: sw, rimHalfW, rimFlangeR: flange } = spec;
  const peak = isRear ? .284 : .282;
  const guides = [
    [sw, peak],
    ...(isRear ? [
      [.1866, .3000], [.1842, .3150], [.1809, .3290], [.1761, .3420],
      [.1709, .3501], [.1630, .35625], [.1530, .3599], [.1350, .3624], [.0950, .3640],
    ] : [
      [.1724, .3000], [.1694, .3140], [.1657, .3250], [.1615, .3340],
      [.1560, .34125], [.1490, .34645], [.1400, .3499], [.1220, .3524], [.0850, .3540],
    ]),
    [0, R],
  ];
  // Chord-length splines, clamped vertical at maximum section and horizontal on the centreline.
  const u = chordLengths(guides);
  const a = new CubicSpline1D(u, guides.map(g => g[0]), 0, -1);
  const r = new CubicSpline1D(u, guides.map(g => g[1]), 1, 0);
  const end = u[u.length - 1];

  // Below maximum section, a short cubic returns to the rolled bead with matching curvature.
  const rise = peak - flange - .0035;
  const k = -.5 * a.M[0], b = ((sw - rimHalfW + .001) / (rise * rise) - k) / rise;
  const station = (t, relief = 0, gradient = 0) => {
    const da = t < 0 ? t * (3 * b * t - 2 * k) : a.deriv(t), dr = t < 0 ? 1 : r.deriv(t);
    const l = Math.hypot(da, dr), na = dr / l, nr = -da / l;
    return {
      a: (t < 0 ? sw + t * t * (b * t - k) : a.eval(t)) + relief * na,
      r: (t < 0 ? peak + t : r.eval(t)) + relief * nr,
      ao: relief < 0 ? .84 : .97, t,
      na: na + gradient * nr, nr: nr - gradient * na,
    };
  };
  const bead = [
    { a: rimHalfW - .0050, r: flange - .0004, ao: .45 },
    { a: rimHalfW - .0046, r: flange + .0012, ao: .63 },
    { a: rimHalfW - .0032, r: flange + .0025, ao: .80 },
  ];
  // Spread the rows on the shallow crown. The shorter front shoulder
  // rolls into the tread a little earlier than the rear one.
  const offset = isRear ? .006 : 0;
  const shoulder = [.045, .054, .061, .067, .073, .080, .088, .100].map(t => t + offset);
  const steps = [
    ...linspace(-rise, 0, 5), .012, .024, .036, ...shoulder,
    .122 + offset, .152 + offset, .186 + offset, end,
  ];
  const ribs = isRear ? [.0268, .0326, .0399] : [.0306, .0358, .0417];
  const marks = [[(isRear ? .262 : .267) - peak, .00031], ...ribs.map(t => [t, -.00027])];
  const outer = steps.filter(t => t >= .045 || marks.every(([m]) => Math.abs(t - m) > .004)).map(t => [t]);
  // Shallow mould grooves and the scuff rib. Both edge tangents meet
  // the carcass, so a narrow band cannot distort the whole sidewall.
  for (const [t, relief] of marks) {
    const gradient = relief / .00093;
    outer.push([t - .00082], [t - .00024, relief, gradient], [t + .00024, relief, -gradient], [t + .00082]);
  }
  outer.sort((p, q) => p[0] - q[0]);
  const inside = [...bead, ...steps.slice(0, -1).map(t => station(t))].reverse();
  return [
    ...bead, ...outer.map(point => station(...point)),
    ...inside.map(p => ({ ...p, a: -p.a, na: p.na == null ? undefined : -p.na, ao: p.ao * .92 })),
  ];
}

// A carbon wheel with ten tapered lands. Front lands finish flush with the rim.
// A deep return stands proud of the rear spider. Heights are along the axle.
const SPOKES = 10, HALF_PITCH = Math.PI / SPOKES;
const WINDOW_ARC = 6, WINDOW_END = 3;
const RING_STEPS = 2 * SPOKES * (WINDOW_END + WINDOW_ARC / 2);
const HUB_EDGE = .0760, HUB_BACK = .0745;
const FACE = {
  front: {
    dish: cubicPts([
      [HUB_EDGE, .1113], [.0795, .11192], [.0815, .11365], [.0850, .1178], [.0890, .1229],
      [.0930, .12665], [.0990, .12955], [.1100, .1328], [.1500, .1434], [.1900, .1540],
      [.2100, .15925], [.2200, .1616], [.2300, .1625],
    ], 0, 0),
    back: pchipPts([[HUB_BACK, .043], [.092, .043], [.110, .052], [.148, .076], [.184, .094], [.214, .102], [.223, .105]]),
    hubRing: .120, rim: .2300, backRim: .2230, land: .0040, taper: .026,
    outer: .2285, outerFillet: .0210, inner: .0855, innerFillet: .0179,
  },
  rear: {
    dish: cubicPts([
      [HUB_EDGE, .0995], [.0795, .10045], [.0815, .10275], [.0850, .10865], [.0890, .11455],
      [.0930, .1182], [.0990, .1203], [.1100, .1215], [.1500, .1250], [.1850, .1288],
      [.1990, .1306], [.2080, .1329], [.2160, .1377], [.2220, .1451], [.2243, .1490],
    ], 0, 1.82),
    back: pchipPts([[HUB_BACK, .037], [.096, .037], [.115, .051], [.150, .065], [.185, .073], [.208, .077], [.214, .079]]),
    hubRing: .105, rim: .2243, backRim: .2140, land: .0031, taper: .036,
    outer: .2145, outerFillet: .0250, inner: .0860, innerFillet: .0183,
  },
};
const faceOf = isRear => isRear ? FACE.rear : FACE.front;

// Meridians from the back of the spider to the inner bead, then from the face to
// the outer bead. All four edges share their exact rings with the adjacent surfaces.
function buildRimBarrelProfile(spec, isRear) {
  const { rimFlangeR: rFl, rimHalfW: hw, rimBeadR: bead } = spec;
  const face = faceOf(isRear), back = face.back.eval(face.backRim);
  const bore = [
    { r: rFl - .0004, a: -hw + .0050, ao: .45 },
    { r: rFl, a: -hw + .0028, ao: .55 },
    { r: rFl - .0006, a: -hw + .0011, ao: .60 },
    { r: rFl - .0024, a: -hw, ao: .65 },
    { r: rFl - .0050, a: -hw, ao: .63, sharp: true },
    { r: bead - .0026, a: -hw + .010, ao: .56 },
    { r: bead - .0076, a: -hw + .030, ao: .45 },
    { r: .216, a: -.106, ao: .40 },
    { r: .214, a: -.085, ao: .38 },
    { r: .214, a: back - .032, ao: .44 },
    { r: lerp(.214, face.backRim, .35), a: back - .013, ao: .46 },
    { r: face.backRim, a: back, ao: .45 },
  ];
  const ring = isRear ? [
    { r: face.rim, a: face.dish.eval(face.rim), ao: .84 },
    { r: .2255, a: .1513, ao: .92 },
    { r: .2263, a: .1540, ao: .90 },
    { r: .2283, a: hw - .0028, ao: .86 },
    { r: .2287, a: hw - .0012, ao: .92 },
    { r: .2297, a: hw - .0002, ao: .95 },
    { r: .2312, a: hw, ao: .95 },
  ] : [
    { r: face.rim, a: face.dish.eval(face.rim), ao: .82, sharp: true },
    { r: face.rim + .0003, a: hw - .0008, ao: .86 },
    { r: face.rim + .0008, a: hw - .0002, ao: .94 },
    { r: face.rim + .0017, a: hw, ao: .95 },
  ];
  const flange = [
    { r: rFl - .0030, a: hw, ao: .95 },
    { r: rFl - .0013, a: hw - .0004, ao: .95 },
    { r: rFl - .0003, a: hw - .0014, ao: .92 },
    { r: rFl, a: hw - .0028, ao: .86 },
    { r: rFl - .0004, a: hw - .0050, ao: .45 },
  ];
  return [bore, [...ring, ...flange]];
}

// Half a window and the corresponding sector boundary. The long edge is a straight
// taper tangent to two fillets. A parallel inset moves the edge and both circular
// ends together, so the roundovers remain concentric through the corners.
function windowOutline(shape) {
  const { inner, outer, innerFillet, outerFillet, land, taper, rim, hub } = shape;
  const rows = [], halfSteps = WINDOW_END + WINDOW_ARC / 2;
  const lean = HALF_PITCH - Math.atan(taper), side = [Math.cos(lean), -Math.sin(lean)];
  const add = (x, y, dx, dy, edgeR, edgeP) => rows.push({
    r: Math.hypot(x, y), p: Math.atan2(x, y), inward: [dx, 0, dy], edgeR, edgeP,
  });
  const corner = (r, f, sign) => {
    const dist = r + sign * f;
    const angle = lean - Math.asin((land / Math.hypot(1, taper) + f) / dist);
    const x = dist * Math.sin(angle), y = dist * Math.cos(angle);
    const fillet = f;
    return { x, y, angle, fillet, end: [x + fillet * side[0], y + fillet * side[1]] };
  };
  const a = corner(inner, innerFillet, 1), b = corner(outer, outerFillet, -1);
  const arc = ({ x, y, fillet }, from, edge, outwards) => {
    const span = Math.acos(clamp(from[0] * side[0] + from[1] * side[1], -1, 1));
    for (const t of linspace(0, 1, WINDOW_ARC + 1)) {
      const k = outwards ? 1 - t : t, s0 = Math.sin((1 - k) * span) / Math.sin(span), s1 = Math.sin(k * span) / Math.sin(span);
      const dx = -(from[0] * s0 + side[0] * s1), dy = -(from[1] * s0 + side[1] * s1);
      add(x - fillet * dx, y - fillet * dy, dx, dy, ...edge(t));
    }
  };
  const start = Math.hypot(...a.end), finish = Math.hypot(...b.end);
  const boundary = (u, edgeR, sideR) => u < .5
    ? [edgeR, HALF_PITCH * (WINDOW_END + u * WINDOW_ARC) / halfSteps]
    : [lerp(edgeR, sideR, 2 * u - 1), HALF_PITCH];
  for (let i = 0; i < WINDOW_END; i++) {
    const p = a.angle * i / WINDOW_END;
    add(inner * Math.sin(p), inner * Math.cos(p), Math.sin(p), Math.cos(p), hub, HALF_PITCH * i / halfSteps);
  }
  arc(a, [-Math.sin(a.angle), -Math.cos(a.angle)], t => boundary(t, hub, start), false);
  for (const t of linspace(0, 1, 6).slice(1, -1)) {
    const x = lerp(a.end[0], b.end[0], t), y = lerp(a.end[1], b.end[1], t);
    add(x, y, -side[0], -side[1], Math.hypot(x, y), HALF_PITCH);
  }
  arc(b, [Math.sin(b.angle), Math.cos(b.angle)], t => boundary(1 - t, rim, finish), true);
  for (let i = WINDOW_END - 1; i >= 0; i--) {
    const p = b.angle * i / WINDOW_END;
    add(outer * Math.sin(p), outer * Math.cos(p), -Math.sin(p), -Math.cos(p), rim, HALF_PITCH * i / halfSteps);
  }
  return rows;
}

// The spoke starts on a turned dish. Carry the tight return around the hub
// on concentric rings before splitting the surface into the ten windows.
function emitSpider(mesh, isRear) {
  const face = faceOf(isRear), hub = .0837, rim = isRear ? .2173 : face.rim;
  const mouth = windowOutline({ ...face, hub, rim });
  const throat = windowOutline({
    ...face, hub: .094, rim: face.backRim,
    land: face.land + .0072, inner: .108, innerFillet: .013,
    outer: face.outer - .0165, outerFillet: .016,
  });
  const turn = (radii, sign) => {
    const shell = sign > 0 ? face.dish : face.back;
    revolveW(mesh, [0, 0, 0], radii.map(r => {
      const slope = shell.deriv(r), na = sign / Math.hypot(1, slope);
      return { r, a: shell.eval(r), nr: -na * slope, na, ao: sign > 0 ? .97 : .48 };
    }), RING_STEPS, { zone: ZONE.CARBON });
  };
  turn([HUB_EDGE, .0788, .0811, hub], 1);
  turn([.094, .084, HUB_BACK], -1);
  if (isRear) turn([rim, .2199, .2222, face.rim], 1);

  const at = (r, p, a) => [r * Math.sin(p), a, r * Math.cos(p)];
  // Roll from the actual slope of the face into the window wall. Offsetting
  // the parallel contour by a constant width keeps the corners tangent even
  // where the dish rises steeply out of the hub or into the rear rim.
  const fillet = (q, out, width, steps) => {
    const shell = out > 0 ? face.dish : face.back, { r, p, inward } = q;
    const base = at(r, p, shell.eval(r)), slope = shell.deriv(r);
    const alpha = Math.atan(out * slope * vDot(inward, at(1, p, 0)));
    const radius = width / (1 + Math.sin(alpha));
    const rows = [];
    for (let i = 0; i <= steps; i++) {
      const t = lerp(alpha, -Math.PI / 2, i / steps);
      const point = vAdd(base, vScale(inward, radius * (Math.sin(alpha) - Math.sin(t))));
      point[1] += out * radius * (Math.cos(t) - Math.cos(alpha));
      const along = vScale(inward, Math.cos(t));
      along[1] = out * Math.sin(t);
      rows.push({ p: point, ao: out > 0 ? .97 - .05 * i / steps : .48,
        n: !i ? vNorm(at(-slope * out, p, out)) : i === steps ? inward : null,
        tangent: vScale(along, out) });
    }
    return rows;
  };
  const wall = mouth.map((q, i) => {
    const top = fillet(q, 1, .00385, 4), bottom = fillet(throat[i], -1, .00145, 2);
    const a = top.at(-1).p, b = bottom.at(-1).p;
    for (const t of [.29, .71]) {
      const p = vLerp(a, b, t * t * (3 - 2 * t)), tangent = vScale(vSub(b, a), 6 * t * (1 - t));
      p[1] = lerp(a[1], b[1], t);
      tangent[1] = b[1] - a[1];
      top.push({ p, tangent, ao: lerp(.92, .48, t) });
    }
    return [...top, ...bottom.reverse()];
  });
  const mirror = ([x, a, y]) => [-x, a, y];
  for (let i = 0; i < wall.length; i++) for (let j = 0; j < wall[i].length; j++) {
    const q = wall[i][j];
    if (q.n) continue;
    const left = i ? wall[i - 1][j].p : mirror(wall[1][j].p);
    const right = i + 1 < wall.length ? wall[i + 1][j].p : mirror(wall.at(-2)[j].p);
    const along = vAdd(vNorm(vSub(q.p, left)), vNorm(vSub(right, q.p)));
    q.n = vNorm(vCross(q.tangent, along));
  }

  const land = (q, t, out) => {
    const r = lerp(q.edgeR, q.r, t), p = lerp(q.edgeP, q.p, t);
    const shell = out > 0 ? face.dish : face.back;
    return { p: at(r, p, shell.eval(r)), n: vNorm(at(-shell.deriv(r) * out, p, out)), ao: out > 0 ? .97 : .48 };
  };
  for (let k = 0; k < SPOKES; k++) for (const side of [1, -1]) {
    const mid = -Math.PI / 2 + k * 2 * HALF_PITCH, co = Math.cos(mid), sn = Math.sin(mid);
    const place = ([x, a, y]) => [y * co - side * x * sn, a, y * sn + side * x * co];
    const vertex = q => mesh.v(place(q.p), place(q.n), ZONE.CARBON, q.ao);
    const quad = (a, b, c, d) => side > 0 ? mesh.quad(a, b, c, d) : mesh.quad(a, d, c, b);
    let prev;
    for (let i = 0; i < wall.length; i++) {
      const f = mouth[i], b = throat[i], row = wall[i].map(vertex);
      // Subdivide across the dished roots only. One span is sufficient on
      // the straight, tapered part of each spoke.
      const lip = (q, out) => {
        const a = vertex(land(q, 0, out));
        return [a, Math.abs(q.r - q.edgeR) > .003 ? vertex(land(q, .5, out)) : a];
      };
      const column = [...lip(f, 1), ...row, ...lip(b, -1).reverse()];
      if (prev) for (let j = 1; j < column.length; j++) {
        const a = prev[j - 1], b = column[j - 1], c = column[j], d = prev[j];
        if (a === d && b === c) continue;
        if (a === d) mesh.tri(a, side > 0 ? b : c, side > 0 ? c : b);
        else if (b === c) mesh.tri(a, side > 0 ? b : d, side > 0 ? d : b);
        else quad(a, b, c, d);
      }
      prev = column;
    }
  }
}

// The centre-lock and tyre use ordered rings with variable angular spacing.
// Rings of different sizes advance one edge at a time in polar angle.
function hubPoint(phi, r, a, ao, zone = ZONE.METAL, slope = null) {
  const c = Math.cos(phi), s = Math.sin(phi);
  return {
    p: [r * c, a, r * s], ao, zone, phi,
    n: slope == null ? null : vNorm([-slope * c, 1, -slope * s]),
  };
}
function hubCircle(count, ...profile) {
  return Array.from({ length: count }, (_, k) => hubPoint(k * TAU / count, ...profile));
}

function emitPolarRings(mesh, rings) {
  let last;
  for (let j = 0; j < rings.length; j++) {
    const row = rings[j], m = row.length;
    const ids = row.map((q, i) => {
      const n = q.n || vCross(
        bisector(row[(i + m - 1) % m].p, q.p, row[(i + 1) % m].p),
        bisector(rings[j - 1][i].p, q.p, rings[j + 1][i].p),
      );
      return mesh.v(q.p, n, q.zone, q.ao);
    });
    if (last) {
      const n = last.length;
      for (let i = 0, k = 0; i < n || k < m;) {
        const a = last[i % n], b = last[(i + 1) % n], c = ids[(k + 1) % m], d = ids[k % m];
        // Choose the shorter connection across a change of pitch. In
        // particular keep a mould groove connected to its own end point.
        const phiA = i < n - 1 ? rings[j - 1][i + 1].phi : TAU;
        const phiB = k < m - 1 ? row[k + 1].phi : TAU;
        const step = i === n ? 1 : k === m ? -1 : n === m || Math.abs(phiA - phiB) < 1e-10 ? 0
          : (rings[j - 1][i].phi + phiA) - (row[k].phi + phiB);
        if (step === 0) mesh.quad(a, b, c, d);
        else if (step < 0) mesh.tri(a, b, d);
        else mesh.tri(a, c, d);
        if (step <= 0) i++;
        if (step >= 0) k++;
      }
    }
    last = ids;
  }
}

// The centre cap has a round lip inside a toothed recess. The recess is
// open all the way down to the small landing at the base of the teeth.
function emitLockCap(mesh, cap, cone) {
  const count = 56, centre = mesh.v([0, cap, 0], [0, 1, 0], ZONE.ALLOY, .89);
  const teeth = (a, ao) => Array.from({ length: count }, (_, k) => hubPoint(
    k * TAU / count, k % 2 ? .0284 : .0262, a, ao, ZONE.ALLOY, 0,
  ));
  const start = mesh.vertexCount;
  emitPolarRings(mesh, [
    hubCircle(count, .02485, cap, .95, ZONE.ALLOY, 0),
    hubCircle(count, .02535, cap - .00045, .86, ZONE.ALLOY),
    hubCircle(count, .0256, cap - .0028, .32, ZONE.ALLOY),
    teeth(cap - .0028, .18),
  ]);
  // Each tooth has a flat machined wall and a sharp intersection with the cap.
  const bottom = teeth(cap - .0028, .18), lip = teeth(cap, .94);
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    const n = vCross(vSub(bottom[j].p, bottom[i].p), vSub(lip[i].p, bottom[i].p));
    mesh.quad(...[bottom[i], bottom[j], lip[j], lip[i]].map(q => mesh.v(q.p, n, q.zone, q.ao)));
  }
  emitPolarRings(mesh, [
    lip,
    hubCircle(count, .03355, cap, .98, ZONE.ALLOY, 0),
    hubCircle(count, .03465, cap - .0004, .95, ZONE.ALLOY),
    hubCircle(count, .0351, cap - .00125, .82, ZONE.ALLOY),
    hubCircle(count, .0351, cone, .65, ZONE.METAL, -1),
  ]);
  for (let i = 0; i < count; i++) mesh.tri(centre, start + (i + 1) % count, start + i);
}

// A sector on a surface of revolution. Follow a rounded rectangle around
// the rim of the detail, then span its centre with strips along the lathe
// profile. The first row shares its angular stations with the next sector.
function hubCell(mesh, { pitch, centre, radius, extent, width, ends, corner, across, profile, rows }) {
  const [a, b] = extent, [lo, hi] = ends, edge = radius * pitch / 2;
  const arc = across + 4, half = arc + 6;
  const path = [];
  for (const sign of [1, -1]) {
    const f = sign > 0 ? lo + corner : hi - corner;
    for (let i = 0; i < arc; i++) {
      const t = (clamp(i, 2, arc - 2) * 2 - arc) / across;
      const theta = (i - clamp(i, 2, arc - 2)) * Math.PI / 6;
      const nx = sign * Math.sin(theta), ny = -sign * Math.cos(theta);
      path.push([sign * (2 * i / arc - 1) * edge, sign > 0 ? a : b,
        sign * (width - corner) * t + nx * corner, f + ny * corner, nx, ny]);
    }
    for (let i = 0; i < 6; i++) {
      const theta = i ? 0 : -Math.PI / 6;
      const nx = sign * Math.cos(theta), ny = sign * Math.sin(theta);
      const s = lerp(lo + corner, hi - corner, clamp(.5 + sign * (i - 3) / 4, 0, 1));
      path.push([sign * edge, lerp(a, b, .5 + sign * (i - 3) / 6),
        sign * (width - corner) + nx * corner, s + ny * corner, nx, ny]);
    }
  }
  const point = (x, y, ...extra) => profile(centre + x / radius, y, ...extra);
  const rings = rows.map(([shift, depth, shade]) => path.map(([x0, y0, x, y, nx, ny]) =>
    shift == null ? point(x0, y0, depth, shade) : point(x + shift * nx, y + shift * ny, depth, shade)));
  const bridge = (a, b, c, d) => {
    const ac = vLen(vSub(a.p, c.p)), bd = vLen(vSub(b.p, d.p));
    if (ac < bd) mesh.quad(a.id, b.id, c.id, d.id);
    else mesh.quad(b.id, c.id, d.id, a.id);
  };
  const len = path.length, vertex = q => mesh.v(q.p, q.n, q.zone, q.ao);
  let ring;
  for (let j = 0; j < rings.length; j++) {
    const row = rings[j], floor = rows[j][3] === 'sharp';
    ring = row.map((q, i) => {
      let n = q.n;
      if (!rows[j][3] || floor) {
        const along = vAdd(vNorm(vSub(q.p, row[(i + len - 1) % len].p)), vNorm(vSub(row[(i + 1) % len].p, q.p)));
        const t0 = vNorm(vSub(q.p, rings[j - 1][i].p));
        const turn = floor ? t0 : vAdd(t0, vNorm(vSub(rings[j + 1][i].p, q.p)));
        n = vCross(along, turn);
      }
      q.id = mesh.v(q.p, n, q.zone, q.ao);
      return floor ? vertex(q) : q.id;
    });
    if (j) for (let i = 0; i < len; i++) {
      const next = (i + 1) % len;
      bridge(rings[j - 1][i], rings[j - 1][next], row[next], row[i]);
    }
  }
  const [shift, depth, shade] = rows.at(-1);
  let prev = ring.slice(2, arc - 1);
  for (let k = 1; k <= 9; k++) {
    const left = (2 - k + len) % len, right = arc - 2 + k;
    const [,, x, y, nx, ny] = path[left];
    const row = [ring[left]];
    for (let i = 1; i < across; i++)
      row.push(vertex(point((x + shift * nx) * (1 - 2 * i / across), y + shift * ny, depth, shade)));
    row.push(ring[right]);
    for (let i = 0; i < across; i++) mesh.quad(prev[i], prev[i + 1], row[i + 1], row[i]);
    prev = row;
  }
  const back = ring.slice(half + 2, half + arc - 1).reverse();
  for (let i = 0; i < across; i++) mesh.quad(prev[i], prev[i + 1], back[i + 1], back[i]);
}

// Eighteen axial sockets in the radiused conical nut. The drives are
// machined to a common depth behind the steeper outer edge of the cone.
function emitLockNut(mesh, cone, seat) {
  const slots = 18, pitch = TAU / slots;
  const section = [
    [.0351, cone], [.0381, cone - .0010], [.0425, cone - .00285],
    [.0468, cone - .00525], [.0494, cone - .0076], [.0511, cone - .0105],
    [.05185, cone - .0145], [.0520, seat + .00135], [.0526, seat],
  ];
  const u = chordLengths(section);
  const radius = new CubicSpline1D(u, section.map(p => p[0]));
  const depth = new CubicSpline1D(u, section.map(p => p[1]));
  const s0 = .0017, s1 = u.at(-1) - .0014;
  const profile = (phi, s, cut, ao) => {
    const floor = cut === null, r = radius.eval(s), a = depth.eval(s);
    if (floor) return hubPoint(phi, r - .0001, seat + .0024, ao, ZONE.TRIM, 0);
    const q = hubPoint(phi, r - .1 * cut, a - cut, ao);
    const dr = radius.deriv(s), da = depth.deriv(s);
    q.n = [-da * Math.cos(phi), dr, -da * Math.sin(phi)];
    return q;
  };
  const boundary = s => Array.from({ length: slots * 5 }, (_, i) => profile(i * pitch / 5, s, 0, .88));
  emitPolarRings(mesh, [hubCircle(56, .0351, cone, .74, ZONE.METAL, -.3), boundary(s0)]);
  emitPolarRings(mesh, [boundary(s1), hubCircle(80, .0526, seat, .56, ZONE.METAL, 0)]);
  for (let k = 0; k < slots; k++) hubCell(mesh, {
    pitch, centre: (k + .5) * pitch, radius: .045, extent: [s0, s1], across: 1,
    width: .0066, ends: [.00475, .02035], corner: .00465, profile,
    rows: [[null, 0, .9, true], [.00035, 0, .94, true], [-.00005, .00028, .79],
      [-.00023, .00075, .54], [-.00047, null, .15, 'sharp']],
  });
}

// Pressed channels around the ten pads on the dished bearing seat.
function emitLockBowl(mesh, top, seat, edgeH) {
  const bowl = cubicPts([
    [.0526, seat], [.0560, seat + .00135], [.0610, seat + .00485], [.0650, seat + .0090],
    [.0682, top - .00312], [.0700, top - .0008],
  ], .2, 1.17);
  const profile = (phi, r, depth, ao) => hubPoint(phi, r, bowl.eval(r) - depth, ao, ZONE.METAL, bowl.deriv(r));
  for (let k = 0; k < SPOKES; k++) hubCell(mesh, {
    pitch: 2 * HALF_PITCH, centre: (2 * k + 1) * HALF_PITCH, radius: .061, extent: [.0526, .0700],
    across: 4, width: .061 * HALF_PITCH - .00155, ends: [.0548, .06835], corner: .00325, profile,
    rows: [[null, 0, .8, true], [.00078, 0, .82, true], [.00019, .00077, .31],
      [-.00019, .00077, .31], [-.00078, 0, .81, true]],
  });
  const lip = [
    [.0700, top - .0008, 1.17], [.0714, top, .08], [.07275, top - .00065, -1.16],
    [.07335, top - .00230, -6.0], [.07355, edgeH + .00058, -6.0],
  ];
  emitPolarRings(mesh, lip.map(([r, a, slope]) => hubCircle(80, r, a, .96, ZONE.ALLOY, slope)));
  // A small shoulder seats the metal ring against the laminate.
  emitPolarRings(mesh, [
    hubCircle(80, .07355, edgeH + .00058, .45, ZONE.TRIM, -.4),
    hubCircle(RING_STEPS, HUB_EDGE, edgeH, .59, ZONE.TRIM, 0),
  ]);
}

function emitCentreLockHub(mesh, isRear, aDiscCenter) {
  const face = faceOf(isRear), top = face.hubRing, seat = top - .0165;
  const cap = top + (isRear ? .0088 : .0077), cone = top + .004;
  emitLockCap(mesh, cap, cone);
  emitLockNut(mesh, cone, seat);
  emitLockBowl(mesh, top, seat, face.dish.eval(HUB_EDGE));

  // Back of the wheel to the bell. The pilot runs through the stationary bearing
  // with a radial clearance, and the shoulder rests against the bell's outer face.
  const backH = face.back.eval(HUB_BACK);
  emitPolarRings(mesh, [
    hubCircle(RING_STEPS, HUB_BACK, backH, .46, ZONE.METAL, 0).map(q => ({ ...q, n: [0, -1, 0] })),
    hubCircle(40, .0695, backH - .0035, .51, ZONE.METAL, 0).map(q => ({ ...q, n: [0, -1, 0] })),
  ]);
  revolveW(mesh, [0, 0, 0], [
    { r: .0695, a: backH - .0035, ao: .51 },
    { r: .0660, a: aDiscCenter + .0362, ao: .45, sharp: true },
    { r: .0555, a: aDiscCenter + .0362, ao: .40, sharp: true },
    { r: .0555, a: aDiscCenter - .0150, ao: .40, sharp: true },
    { r: .0215, a: aDiscCenter - .0150, ao: .35, sharp: true },
    { r: .0215, a: aDiscCenter - .0630, ao: .32, sharp: true },
  ], 40, { zone: ZONE.METAL });

  // Flat inboard end of the pilot, with a separate normal at its rim.
  const w = aDiscCenter - .063;
  const centre = mesh.v([0, w, 0], [0, -1, 0], ZONE.METAL, .3, .5, .5);
  const rim = hubCircle(40, .0215, w, .3, ZONE.METAL, 0).map(({ p, n, phi, zone, ao }) =>
    mesh.v(p, vScale(n, -1), zone, ao, .5 + .5 * Math.cos(phi), .5 + .5 * Math.sin(phi)));
  for (let i = 0; i < rim.length; i++) mesh.tri(centre, rim[i], rim[(i + 1) % rim.length]);
}

// The front valve seats on the wall of the window. The rear one stands
// on the deeper rim return. The collar, neck, nut and cap share a profile.
function emitValveStem(mesh, isRear) {
  const a = isRear ? .155 : .141, base = isRear ? .2265 : .2221;
  const stem = [
    [-.0060, .0060], [-.0015, .00755], [.0011, .00755], [.0025, .0063],
    [.0031, .00465], [.0040, .0046], [.0046, .0060], [.0075, .0060],
    [.0081, .0039], [.0116, .0037], [.0122, .00465], [.0131, .00485],
    [.0228, .00465], [.0237, .0043], [.0247, .00265], [.0252, .0012],
  ];
  const angle = isRear ? .84 : .95;
  const spine = stem.map(([d]) => [0, a + d * Math.cos(angle), -base + d * Math.sin(angle)]);
  emitSolidSweep(mesh, spine, (t, th) => {
    const i = Math.round(t * (stem.length - 1));
    const r = stem[i][1] * ((i === 6 || i === 7) && Math.round(th * 6 / Math.PI) % 2 ? .866 : 1);
    return [r * Math.cos(th), r * Math.sin(th)];
  }, { nSect: 12, zone: ZONE.ALLOY, ao: .9, refUp: [1, 0, 0] });
}

// A pair of friction rings share their inner outline with the radial ducts.
// Every third passage opens into a drive socket between the ring and bell.
function emitSpinningBrakeRotor(mesh, isRear) {
  const brk = isRear ? PKG.brakeR : PKG.brakeF;
  const { outerR: outer, innerR: inner } = brk;
  const half = brk.thick / 2, centre = -brk.wOffset, vent = .0045, chamfer = .0022;
  const vanes = 36, pitch = TAU / vanes, angles = [];
  for (let k = 0; k < vanes; k++) angles.push(k * pitch - .014, k * pitch + .014);
  const length = angles.length, socket = i => i % 6 === 1 || i % 6 === 2;
  const point = (i, r, a) => {
    const t = angles[i % length];
    return [r * Math.cos(t), centre + a, r * Math.sin(t)];
  };
  const plane = (a, b, c, d, zone, ao) => {
    const n = vCross(vSub(b, a), vSub(d, a));
    mesh.quad(...[a, b, c, d].map(p => mesh.v(p, n, zone, ao)));
  };
  const turn = (sections, zone, closed = false) => {
    for (let k = 0; k < sections[0].length - (closed ? 0 : 1); k++) {
      const j = (k + 1) % sections[0].length;
      for (let i = 0; i < length; i++) {
        const p = sections[i], q = sections[(i + 1) % length];
        plane(p[k], q[k], q[j], p[j], zone, zone === ZONE.DISC ? .82 : .62);
      }
    }
  };
  const bore = i => inner + (socket(i) ? .00535 : 0);
  for (const side of [-1, 1]) {
    const plates = angles.map((_, i) => {
      const r = bore(i);
      const profile = [
        [r, vent], [r, half - chamfer], [r + chamfer, half],
        [outer - chamfer, half], [outer, half - chamfer], [outer, vent],
      ];
      if (side < 0) profile.reverse();
      return profile.map(([radius, a]) => point(i, radius, side * a));
    });
    turn(plates, ZONE.DISC);
  }
  const wall = (...p) => plane(...p, ZONE.DISC, .48);
  for (let i = 0; i < length; i++) {
    const a = point(i, bore(i), -vent), b = point(i, outer, -vent);
    const c = point(i, outer, vent), d = point(i, bore(i), vent);
    const e = point(i + 1, bore(i + 1), -vent), f = point(i + 1, outer, -vent);
    const g = point(i + 1, outer, vent), h = point(i + 1, bore(i + 1), vent);
    if (i % 2) {
      wall(a, e, f, b);
      wall(d, c, g, h);
    } else {
      wall(a, d, c, b);
      wall(e, f, g, h);
      wall(a, e, h, d);
      wall(b, c, g, f);
    }
  }
  const bell = angles.map((_, i) => [
    [.056, .036], [.077, .036], [inner - .016, half + .003], [inner - .012, half],
    [inner - (socket(i) ? .0058 : .0010), half], [inner - (socket(i) ? .0058 : .0010), -half],
    [inner - .012, -half], [.079, .017], [.056, .024],
  ].map(([r, a]) => point(i, r, a)));
  turn(bell, ZONE.METAL, true);

  // The full shank passes through the drive slot. Undercut both heads so
  // the rotor and the floating retainer share no coplanar faces.
  const section = [
    [-half - .0024, .0073], [-half - .00085, .0081], [-half - .00022, .00504],
    [half + .00022, .00504], [half + .00085, .0081], [half + .0024, .0073],
  ];
  for (let i = 0; i < vanes; i += 3) {
    const t = (i + .5) * pitch, c = Math.cos(t), s = Math.sin(t);
    const spine = section.map(([a]) => [(inner - .0003) * c, centre + a, (inner - .0003) * s]);
    emitSolidSweep(mesh, spine, (u, th) => {
      const r = section[Math.round(u * (section.length - 1))][1];
      return [r * Math.cos(th), r * Math.sin(th)];
    }, { nSect: 10, zone: ZONE.ALLOY, ao: .82, refUp: [c, 0, s] });
  }
}

// The fine transverse mould seams repeat every six degrees across the outer
// shoulder on both slicks in 003, 004 and 007. Taper them to zero on either
// side. A denser angular grid is only needed across this band of the section.
function emitTyre(mesh, spec, isRear) {
  const profile = buildTyreProfile(spec, isRear);
  const first = profile.findIndex(q => q.t >= .045);
  const last = profile.findIndex(q => q.t >= .100);
  const rubber = { zone: ZONE.TYRE };
  revolveW(mesh, [0, 0, 0], profile.slice(0, first + 1), RING_STEPS, rubber);
  revolveW(mesh, [0, 0, 0], profile.slice(last), RING_STEPS, rubber);
  const pitch = TAU / 60, half = .00245, offset = isRear ? .006 : 0;
  const amplitude = t => -.00022 * sstep5(.045, .056, t - offset) * sstep5(.100, .078, t - offset);
  const rings = profile.slice(first, last + 1).map(({ r, a, nr, na, t, ao }, i) => {
    const row = [], d = amplitude(t), slope = (amplitude(t + 1e-5) - amplitude(t - 1e-5)) * 5e4;
    const point = (phi, x = 1) => {
      const weight = .5 + .5 * Math.cos(Math.PI * x);
      const radius = r + nr * d * weight, axle = a + na * d * weight;
      const rad = nr - na * slope * weight, axial = na + nr * slope * weight;
      const tan = d * Math.PI * Math.sin(Math.PI * x) / (2 * half * radius);
      const c = Math.cos(phi), s = Math.sin(phi);
      row.push({ p: [radius * c, axle, radius * s], n: [rad * c - tan * s, axial, rad * s + tan * c],
        phi, zone: ZONE.TYRE, ao });
    };
    if (!i || i === last - first) {
      for (let k = 0; k < RING_STEPS; k++) point(k * TAU / RING_STEPS);
    } else {
      for (let k = 0; k < 60; k++) {
        point(k * pitch);
        for (const x of [-1, -.25, .25, 1]) point((k + .5) * pitch + x * half, x);
      }
    }
    return row;
  });
  emitPolarRings(mesh, rings);
}

function buildWheelMesh(isRear) {
  const spec = isRear ? PKG.tyreR : PKG.tyreF;
  const brk = isRear ? PKG.brakeR : PKG.brakeF;
  const mesh = new CarMesh();

  // 1. The tread is round here. Its footprint forms after spin and camber at draw time.
  mesh.label('tyre');
  emitTyre(mesh, spec, isRear);

  // 2. Stepped laminated carbon rim barrel & chamfered bead flanges
  mesh.label('barrel');
  for (const profile of buildRimBarrelProfile(spec, isRear)) revolveW(mesh, [0, 0, 0], profile, RING_STEPS, { zone: ZONE.CARBON });

  // 3. Spider: ten lands and their windows
  mesh.label('spokes');
  emitSpider(mesh, isRear);

  // 4. Centre-lock hub
  mesh.label('centre lock');
  emitCentreLockHub(mesh, isRear, -brk.wOffset);

  // 5. Machined 6 o'clock valve stem
  mesh.label('valve');
  emitValveStem(mesh, isRear);

  // 6. Spinning ventilated carbon-carbon brake disc, brake bell & floating drive bobbins
  mesh.label('rotor');
  emitSpinningBrakeRotor(mesh, isRear);

  return mesh.build();
}

function buildFrontWheel() { return buildWheelMesh(false); }
function buildRearWheel() { return buildWheelMesh(true); }

// ---- Wheelhouse and fixed hardware ----

// The wheelhouse is open to the pressure outlets. Its inboard return clears the
// louvre wells. Its outer edge turns back before the lower face of the extractor.
// Edge stations [angle in degrees from aft, |w|] follow radial body sections.
const HOUSING = {
  front: {
    // The upper part of the drum nestles under the bonnet. Blend the
    // sides into a broad relief for the low point of the extraction shelf.
    radius: [[35, .4011], [58, .4000], [79, .3980], [91, .3975], [113, .39935],
      [133, .3997], [155, .3941], [171, .3883], [181, .3889], [193, .3974], [206, .4115]],
    inner: [[35, .711], [49, .704], [63, .697], [77, .686], [92, .682],
      [106, .682], [116, .672], [132, .636], [148, .624], [162, .623], [178, .6225], [206, .6225]],
    outer: [[35, .811], [52, .810], [59, .811], [70, .846], [80, .905], [90, .925],
      [101, .922], [112, .907], [124, .935], [138, .965], [151, .970], [179, .970], [206, .970]],
  },
  rear: {
    radius: [[54, .4042], [79, .4103], [95, .4110], [122, .4075], [139, .4051],
      [152, .4024], [175, .3941], [190, .3922], [200, .3965], [215, .41]],
    inner: [[54, .692], [65, .689], [83, .680], [105, .674], [116, .661], [126, .651],
      [134, .637], [143, .630], [150, .631], [160, .636], [170, .641], [182, .624], [198, .575], [215, .564]],
    outer: [[54, .801], [68, .803], [75, .810], [80, .828], [86, .875], [94, .921],
      [104, .918], [117, .896], [127, .914], [145, .966], [160, .972], [215, .972]],
  },
};

// The front liner returns into the fender leg. On the inboard side the
// trailing edge opens up to clear the stream over the wing. Positions run
// from the back of the cooling duct to the outboard stay [w, degrees, r].
const APRON = [
  [.615, 174.20, .4055], [.628, 176.4, .4030], [.655, 182.8, .3930],
  [.693, 188.4, .3910], [.745, 193.8, .3960], [.804, 197.7, .4050],
  [.861, 200.5, .4140], [.905, 202.3, .4260], [.935, 203.95, .4398],
  [.955, 204.8, .4330], [.970, 205.0, .4260],
];
const apronAngle = cubicPts(APRON.map(([w, d]) => [w, d]));
const apronRadius = cubicPts(APRON.map(([w, , r]) => [w, r]));

function emitWheelhouseLiner(mesh, isRear) {
  const spec = isRear ? PKG.tyreR : PKG.tyreF, arch = isRear ? PKG.archR : PKG.archF;
  const edges = isRear ? HOUSING.rear : HOUSING.front;
  const inner = cubicPts(edges.inner, 0, 0), outer = cubicPts(edges.outer, 0, 0);
  // Keep the tub on its own fair stations. Its lower turn is independent
  // of the outer arch and the ride-height controls in the driving model.
  const first = edges.inner[0][0], last = edges.inner.at(-1)[0];
  const crown = cubicPts(edges.radius);
  const shell = analyticSurface((degrees, v) => {
    const wi = inner.eval(degrees), wo = outer.eval(degrees);
    const w = lerp(wi, wo, v);
    const end = isRear ? last : apronAngle.eval(w);
    const k = clamp((degrees - 147) / (last - 147), 0, 1);
    const d = degrees - (last - end) * k * k * (2 - k);
    const theta = d * Math.PI / 180;
    const reach = isRear ? .118 : .145 + .023 * Math.cos(theta) ** 2;
    const returnSize = (isRear ? .039 : .043) * Math.max(0, 1 - (w - wi) / reach) ** 2;
    let radius = crown.eval(d) - returnSize;
    if (!isRear) {
      // Crown of the arch. The two laminate skins nest under the low
      // part of the bonnet and separate again at both sides of the duct.
      radius -= .00196 * sstep5(71, 102, d) * sstep5(142, 112, d)
        * sstep5(.652, .744, w) * sstep5(.914, .812, w);
      const begin = 148 + 46 * sstep5(.615, .944, w);
      const t = clamp((d - begin) / (end - begin), 0, 1);
      const curl = t * t * t * (3 - 2 * t);
      radius = lerp(radius, apronRadius.eval(w), curl);
    }
    return [arch.s + radius * Math.cos(theta), w, spec.loadedH + radius * Math.sin(theta)];
  });
  // The inboard curl dies out well before midspan. Keep most of the
  // radial sections there, then bridge the cylindrical part directly.
  const rows = isRear ? linspace(first, last, 61) : [...linspace(first, 185, 55), ...linspace(185, last, 17).slice(1)];
  const t = isRear ? [0, .042, .09, .145, .212, .29, .379, .495, .65, .82, 1]
    : [0, .043, .09, .148, .21, .279, .348, .421, .51, .608, .703, .805, .91, 1];
  emitThickSurface(mesh, shell, rows, t,
    isRear ? .0018 : .0012, { zone: ZONE.CARBON, ao: (_, v) => .30 + .11 * v });
  if (isRear) {
    mesh.label('rearDuct');
    emitRearDuct(mesh, shell, inner, outer);
    mesh.label('archBell');
    emitRearArchReturn(mesh, outer, crown);
  } else emitFrontArchReturn(mesh, outer, crown);
}

// The front of the rear wheelhouse turns up into the rear clam. Its upper
// flange follows the inside of the removable cover. Below, the flange sits
// against the tub. Air from the tyre can escape along the outboard edge.
function emitRearDuct(mesh, liner, inner, outer) {
  const rail = (d, t) => {
    const w = lerp(.654, .919, t);
    const v = (w - inner.eval(d)) / (outer.eval(d) - inner.eval(d));
    const { p, n } = liner.frame(d, v);
    return vSub(p, vScale(n, .00235));
  };
  const roof = (s, t) => {
    const { p, n } = panelFrame('clam', s, lerp(.655, .909, t));
    return vSub(p, vScale(n, .00594));
  };
  const section = analyticSurface((u, t) => {
    const s = 1.029 + .047 * (1 - t) ** 2;
    if (u < 0) return roof(s + u * .272, t);
    const end = 150 + t * 3;
    if (u > 1) return rail(end + (u - 1) * 26, t);
    const a = roof(s, t), d = rail(end, t);
    const b = vAdd(a, vScale(vSub(roof(s + .0001, t), a), 905));
    const c = vAdd(d, vScale(vSub(rail(end - .01, t), d), 895));
    return vLerp(vLerp(vLerp(a, b, u), vLerp(b, c, u), u), vLerp(vLerp(b, c, u), vLerp(c, d, u), u), u);
  });
  emitThickSurface(mesh, section, [-.045, 0, .048, .107, .182, .27, .36, .47, .56,
    .65, .74, .82, .89, .95, 1, 1.068, 1.13], [0, .038, .08, .14, .22, .314, .423, .559, .737, .87, 1],
  .00135, { zone: ZONE.CARBON, ao: .34 });
}

// Return of the arch. From front to back the inner lip parts from the
// moulded tub, opening a channel into the long slot, then tapers away at
// the rear where the suspension is exposed.
const REAR_ARCH_RETURN = [
  // angle   inner w, r      outer w, r
  [58, .989, .401, 1.018, .390],
  [65, .965, .406, 1.023, .3895],
  [73, .945, .404, 1.026, .388],
  [83, .940, .399, 1.027, .386],
  [93, .945, .395, 1.028, .3855],
  [104, .952, .399, 1.028, .3855],
  [115, .951, .402, 1.026, .3862],
  [126, .950, .408, 1.023, .3865],
  [139, .941, .405, 1.016, .3865],
  [152, .945, .403, 1.007, .386],
  [168, .942, .398, .995, .3848],
  [184, .939, .394, .985, .3858],
  [198, .951, .399, .979, .3925],
];
function emitRearArchReturn(mesh, tub, crown) {
  const [wi, ri, wo, ro] = [1, 2, 3, 4].map(i =>
    cubicPts(REAR_ARCH_RETURN.map(k => [k[0], k[i]])));
  const shell = analyticSurface((d, v) => {
    const t = d * Math.PI / 180, w = lerp(wi.eval(d), wo.eval(d), v);
    const curved = lerp(ri.eval(d), ro.eval(d), v * (1.15 - .15 * v));
    const lap = lerp(crown.eval(d) + .00328, ro.eval(d), sstep(tub.eval(d) + .0003, wo.eval(d), w));
    const r = lerp(curved, lap, sstep5(110, 123, d));
    return [PKG.sRear + r * Math.cos(t), w, PKG.tyreR.loadedH + r * Math.sin(t)];
  });
  emitThickSurface(mesh, shell, linspace(58, 198, 53), [0, .34, .61, .75, .835, .90, .96, 1],
    .00125, { zone: ZONE.CARBON, ao: .36 });
}

// Turn the outboard wall of the front wheelhouse under the fender's rolled
// hem. In the forward quadrant it laps the inboard tub. Farther aft they
// part to leave the pressure relief slot below the bonnet outlet. The rails
// follow the two fender skins in [degrees from aft, half width, radius].
const FRONT_ARCH_RETURN = [
  [35, .858, .404, 1.014, .400],
  [49, .850, .410, 1.019, .394],
  [59, .849, .408, 1.021, .390],
  [65, .879, .403, 1.023, .387],
  [71, .921, .399, 1.024, .385],
  [79, .957, .397, 1.026, .383],
  [91, .963, .395, 1.028, .381],
  [102, .960, .393, 1.026, .377],
  [112, .946, .398, 1.026, .378],
  [121, .934, .404, 1.025, .379],
  [135, .934, .407, 1.023, .380],
  [148, .943, .404, 1.019, .381],
  [160, .950, .396, 1.013, .383],
  [174, .952, .389, .999, .385],
  [184, .950, .390, .993, .389],
  [194, .947, .401, .989, .398],
];

function emitFrontArchReturn(mesh, tub, crown) {
  const [wi, ri, wo, ro] = [1, 2, 3, 4].map(i =>
    cubicPts(FRONT_ARCH_RETURN.map(k => [k[0], k[i]])));
  const shell = analyticSurface((d, v) => {
    const t = d * Math.PI / 180, w = lerp(wi.eval(d), wo.eval(d), v);
    const loft = lerp(ri.eval(d), ro.eval(d), v * v);
    // Parallel laps leave room for a film of adhesive on the forward arc.
    const lap = lerp(crown.eval(d) + .0019, ro.eval(d), sstep(tub.eval(d), wo.eval(d), w));
    const radius = lerp(loft, lap, sstep5(118, 132, d));
    return [PKG.sFront + radius * Math.cos(t), w, PKG.tyreF.loadedH + radius * Math.sin(t)];
  });
  emitThickSurface(mesh, shell, linspace(35, 194, 61), [0, .115, .24, .4, .56, .689, .81, .914, 1],
    .0012, { zone: ZONE.CARBON, ao: .45 });
}

// Six-piston caliper straddling the carbon disc.
function emitMonoblockCaliper(mesh, opts) {
  const {
    sHub, hHub, wDisc, rOut, rIn, halfThick,
    thetaStart, thetaEnd, partRight,
  } = opts;

  const gapAxial = 0.0032; // 3.2 mm air gap on both sides of brake rotor
  const gapRadial = 0.0040; // 4.0 mm radial clearance above rotor OD
  const cheekThick = 0.023;
  const wIn0 = wDisc - halfThick - gapAxial - cheekThick;
  const wIn1 = wDisc - halfThick - gapAxial;
  const wOut0 = wDisc + halfThick + gapAxial;
  const wOut1 = wDisc + halfThick + gapAxial + cheekThick;
  const rInner = Math.max(rIn + 0.008, rOut - 0.064);
  const rBridgeIn = rOut + gapRadial;
  const rBridgeOut = rBridgeIn + 0.013;

  // Sweep a sculpted rounded cheek along the caliper arc (thetaStart -> thetaEnd)
  const emitCheek = (wA, wB, isOutboard) => {
    const nArc = 14;
    const spine = new Array(nArc);
    const wMid = 0.5 * (wA + wB);
    const hw = 0.5 * (wB - wA);
    const rMid = 0.5 * (rInner + rBridgeOut - 0.004);
    const hr = 0.5 * (rBridgeOut - 0.004 - rInner);
    for (let i = 0; i < nArc; i++) {
      const t = i / (nArc - 1);
      const th = lerp(thetaStart, thetaEnd, t);
      spine[i] = [sHub + rMid * Math.cos(th), wMid, hHub + rMid * Math.sin(th)];
    }
    emitSolidSweep(mesh, spine, (t, phi) => {
      // Taper leading & trailing ends smoothly like a forged monoblock racing caliper
      const endTaper = sstep(0, 0.14, t) * sstep(1, 0.86, t);
      const scaleR = lerp(0.68, 1.0, endTaper);
      const scaleW = lerp(0.72, 1.0, endTaper);
      // Piston blisters on the outer face.
      const pWave = Math.pow(Math.max(0, Math.sin(clamp((t - 0.08) / 0.84, 0, 1) * Math.PI * 3)), 1.4);
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const p = 3.2; // crisp chamfered billet profile
      const yn = (cp < 0 ? -1 : 1) * Math.pow(Math.abs(cp), 2 / p);
      const zn = (sp < 0 ? -1 : 1) * Math.pow(Math.abs(sp), 2 / p);
      const faceSign = isOutboard ? 1 : -1; // local N of the sweep is the axle direction
      const blister = (yn * faceSign > 0.25 ? 0.0032 * pWave * Math.max(0, yn * faceSign) : 0);
      return [yn * hw * scaleW + faceSign * blister, zn * hr * scaleR];
    }, {
      nSect: 14, zone: ZONE.METAL, ao: isOutboard ? 0.84 : 0.62,
      part: partRight, capStart: true, capEnd: true, refUp: [0, 1, 0],
    });
  };

  emitCheek(wIn0, wIn1, false);
  emitCheek(wOut0, wOut1, true);

  // Leave cooling slots between the bridge ribs.
  const ribFracs = [0.09, 0.36, 0.64, 0.91];
  const rBrMid = 0.5 * (rBridgeIn + rBridgeOut);
  const hrBr = 0.5 * (rBridgeOut - rBridgeIn);
  const wBrMid = 0.5 * (wIn0 + wOut1);
  const hwBr = 0.5 * (wOut1 - wIn0) - 0.002;
  for (let k = 0; k < ribFracs.length; k++) {
    const th = lerp(thetaStart, thetaEnd, ribFracs[k]);
    const c = Math.cos(th), sn = Math.sin(th);
    const halfArcLen = (k === 0 || k === ribFracs.length - 1) ? 0.011 : 0.0085;
    emitBox(
      mesh,
      [sHub + rBrMid * c, wBrMid, hHub + rBrMid * sn],
      [c, 0, sn],       // radial
      [0, 1, 0],        // axial across disc
      hrBr, hwBr, halfArcLen,
      ZONE.CARBON, 0.72, partRight,
    );
  }

  // Caps on the outer face and mounting ears on the inner cheek.
  function boss(fraction, r, w0, w1, radius, zone, ao) {
    const angle = lerp(thetaStart, thetaEnd, fraction), c = Math.cos(angle), s = Math.sin(angle);
    const at = w => [sHub + r * c, w, hHub + r * s];
    emitSolidSweep(mesh, [at(w0), at(w1)], (_t, a) => [radius * Math.cos(a), radius * Math.sin(a)],
      { nSect: 10, zone, ao, part: partRight, refUp: [c, 0, s] });
  }
  for (const f of [.22, .5, .78]) boss(f, lerp(rInner, rOut, .52), wOut1 - .003, wOut1 + .0035, .0115, ZONE.ALLOY, .9);
  for (const f of CALIPER_EARS) boss(f, rInner + .006, wIn0 - .016, wIn0 + .006, .011, ZONE.METAL, .65);
}

// Compact billet aluminum wheel upright / hub carrier bridging the brake caliper and suspension ball-joints.
function emitWheelUpright(mesh, opts) {
  const {
    sHub, hHub, wDisc, halfThick, rDiscOut,
    susp, isRear, calTheta0, calTheta1, partRight,
  } = opts;

  const wHubOut = wDisc - halfThick - 0.003; // 3 mm inboard of the rotor
  const wHubIn = wHubOut - 0.044;
  const wCore = 0.5 * (wHubIn + wHubOut);

  // 1. Machined wheel-bearing hub carrier barrel (inboard of brake disc)
  const carrierProf = [
    { r: 0.022, a: wHubOut, zone: ZONE.METAL, ao: 0.55, sharp: true },
    { r: 0.056, a: wHubOut, zone: ZONE.METAL, ao: 0.68, sharp: true },
    { r: 0.059, a: wCore, zone: ZONE.METAL, ao: 0.72 },
    { r: 0.056, a: wHubIn, zone: ZONE.METAL, ao: 0.62, sharp: true },
    { r: 0.022, a: wHubIn, zone: ZONE.METAL, ao: 0.48, sharp: true },
  ];
  revolveW(mesh, [sHub, 0, hHub], carrierProf, 36, { part: partRight, closedProfile: true });

  if (isRear) {
    // Outboard gaiter over the end of the half-shaft. Its smaller opening
    // follows the shaft into the inboard side of the bearing carrier.
    const boot = [
      [.026, 0], [.034, 0], [.036, .002], [.036, .005], [.033, .007],
      [.035, .009], [.035, .011], [.031, .014], [.033, .016], [.032, .018],
      [.029, .020], [.029, .024], [.026, .024],
    ].map(([r, d]) => ({ r, a: wHubIn - d, sharp: !d || d === .024 }));
    revolveW(mesh, [sHub, 0, hHub], boot, 28,
      { part: partRight, zone: ZONE.TRIM, ao: .65, closedProfile: true });
  }

  // Grow each arm from the bearing housing, leaving its central bore clear for the axle.
  const wMaxInboard = wHubOut - 0.003;
  const emitArm = (pEnd, r0, r1, offset = 0, addBoss = true) => {
    const dx = pEnd[0] - sHub, dy = pEnd[2] - hHub, e = .046 / Math.hypot(dx, dy);
    const pStart = [sHub + e * dx, wCore + offset, hHub + e * dy];
    const pClampedEnd = [pEnd[0], Math.min(pEnd[1], wMaxInboard - r1 * 0.8), pEnd[2]];
    const pMid = vLerp(pStart, pClampedEnd, 0.5);
    emitSolidSweep(
      mesh,
      [pStart, pMid, pClampedEnd],
      (t, th) => {
        const ra = lerp(r0, r1, t);
        return [ra * 0.72 * Math.cos(th), ra * 1.15 * Math.sin(th)];
      },
      { nSect: 10, zone: ZONE.METAL, ao: 0.74, part: partRight, refUp: [0, 1, 0] },
    );
    if (addBoss) {
      // Machined spherical ball-joint clevis housing tucked cleanly inboard of brake rotor
      const wBossOut = Math.min(pEnd[1] + 0.006, wMaxInboard);
      const wBossIn = wBossOut - 0.020;
      emitSolidSweep(
        mesh,
        [[pEnd[0], wBossIn, pEnd[2]], [pEnd[0], wBossOut, pEnd[2]]],
        (_t, th) => [0.0135 * Math.cos(th), 0.0135 * Math.sin(th)],
        { nSect: 10, zone: ZONE.ALLOY, ao: 0.85, part: partRight, refUp: [1, 0, 0] },
      );
    }
  };

  emitArm(susp.upperOut, .024, .014);
  emitArm(susp.lowerOut, .024, .014);
  emitArm(susp.pushOut, .018, .012, -.008);
  emitArm(susp.steerOut, .019, .012, -.006);

  // Twin legs from the bearing hub to the caliper mounting ears.
  const rEar = Math.max((isRear ? PKG.brakeR.innerR : PKG.brakeF.innerR) + 0.014, rDiscOut - 0.058);
  const wCalIn = wDisc - halfThick - 0.0032 - 0.023 - 0.006;
  for (const frac of CALIPER_EARS) {
    const th = lerp(calTheta0, calTheta1, frac);
    const earPt = [sHub + rEar * Math.cos(th), wCalIn, hHub + rEar * Math.sin(th)];
    emitArm(earPt, .021, .012, 0, false);
  }
}

// The fixed carbon fairing visible through the aft front spokes in 003 wraps
// around the caliper bridges and leaves both ends open to the cooling stream.
// The thin inboard backing plate leaves a central inlet for the radial disc vents.
function emitBrakeFairing(mesh, opts) {
  const { sHub, hHub, wDisc, rOut, rIn, halfThick, thetaStart, thetaEnd, partRight } = opts;
  const panel = (profile, start, end, count, edge) => {
    const dist = chordLengths(profile);
    const radius = new CubicSpline1D(dist, profile.map(p => p[0]));
    const axle = new CubicSpline1D(dist, profile.map(p => p[1]));
    const shell = analyticSurface((u, t) => {
      const trim = edge * (1 - sstep(0, .024, t));
      const phi = lerp(start + trim, end - trim, u), r = radius.eval(t);
      return [sHub + r * Math.cos(phi), wDisc + axle.eval(t), hHub + r * Math.sin(phi)];
    });
    emitThickSurface(mesh, shell, linspace(0, 1, count), dist, .0016,
      { zone: ZONE.CARBON, part: partRight, ao: .72, mirror: false });
  };
  const radial = rOut + .022, inner = rIn + .006;
  const start = thetaStart - .17, end = thetaEnd + .17;
  panel([
    [inner, .043], [inner + .006, .048], [inner + .016, .0505], [inner + .035, .0520],
    [radial - .024, .051], [radial - .010, .049], [radial - .003, .045],
    [radial, .036], [radial, .017], [radial, -.006], [radial, -.026],
  ], start, end, 19, .10);
  const backing = -halfThick - .0048;
  panel([
    [rIn - .019, backing], [rIn + .005, backing - .0004],
    [.181, backing], [.192, backing + .0015], [.201, backing + .006],
    [.205, backing + .013], [.206, backing + .022],
  ], end + .006, start + TAU - .006, 43, 0);
}

// Construct right-side fixed hardware in the bearing's frame, then incline it about the hub.
// The inboard suspension defines its ball joints in car coordinates. Transform those points
// back first so the arms still meet the clevis centres after camber is applied.
function emitBrakeCarriers(mesh, isRear) {
  const tyre = isRear ? PKG.tyreR : PKG.tyreF;
  const disc = isRear ? PKG.brakeR : PKG.brakeF;
  const wHub = isRear ? PKG.halfTrackR : PKG.halfTrackF, hHub = tyre.loadedH;
  const pts = isRear ? SUSP_PTS.rear : SUSP_PTS.front;
  const c = Math.cos(tyre.camber), s = -Math.sin(tyre.camber);
  const joint = ([z, w, h]) => [
    z, wHub + (w - wHub) * c + (h - hHub) * s, hHub - (w - wHub) * s + (h - hHub) * c,
  ];
  const calTheta0 = isRear ? 2.72 : -.70, calTheta1 = isRear ? 3.91 : .49;
  const axle = {
    sHub: isRear ? PKG.sRear : PKG.sFront, hHub,
    wDisc: wHub - disc.wOffset, halfThick: disc.thick * .5,
    partRight: isRear ? PKG.PART.UPRIGHT_RR : PKG.PART.UPRIGHT_FR,
  };
  const start = mesh.vertexCount, first = mesh.i.length;
  const caliper = { ...axle, rOut: disc.outerR, rIn: disc.innerR, thetaStart: calTheta0, thetaEnd: calTheta1 };
  emitMonoblockCaliper(mesh, caliper);
  emitBrakeFairing(mesh, caliper);
  emitWheelUpright(mesh, {
    ...axle, isRear, calTheta0, calTheta1, rDiscOut: disc.outerR,
    susp: {
      upperOut: joint(pts.upperOut), lowerOut: joint(pts.lowerOut), pushOut: joint(pts.pushOut),
      steerOut: joint(isRear ? pts.toeLinkOut : pts.trackRodOut),
    },
  });
  const end = mesh.vertexCount;
  for (let i = 3 * start; i < 3 * end; i += 3) {
    const x = mesh.p[i] - wHub, y = mesh.p[i + 1] - hHub;
    const nx = mesh.n[i], ny = mesh.n[i + 1];
    mesh.p[i] = wHub + c * x - s * y;
    mesh.p[i + 1] = hHub + s * x + c * y;
    mesh.n[i] = c * nx - s * ny;
    mesh.n[i + 1] = s * nx + c * ny;
  }
  mesh.mirrorRange(start, first);
  mesh.part.fill(isRear ? PKG.PART.UPRIGHT_RL : PKG.PART.UPRIGHT_FL, end);
}

// Add spun carbon wheelhouse liners, 6-piston monoblock brake calipers, and uprights to bodyMesh.
function addWheelhouseAndBrakes(bodyMesh) {
  const prevPart = bodyMesh.curPart;
  bodyMesh.curPart = PKG.PART.BODY;
  bodyMesh.label('frontLiner');
  emitWheelhouseLiner(bodyMesh, false);
  bodyMesh.label('rearLiner');
  emitWheelhouseLiner(bodyMesh, true);
  bodyMesh.label('frontBrakes');
  emitBrakeCarriers(bodyMesh, false);
  bodyMesh.label('rearBrakes');
  emitBrakeCarriers(bodyMesh, true);
  bodyMesh.curPart = prevPart;
}

export { buildFrontWheel, buildRearWheel, addWheelhouseAndBrakes };
