// Floor, central rear fixture, wraparound wing and light signatures.
import { ZONE } from '../../carslot.js';
import { addFloor } from './floor.js';
import { addTailWing, lightBar } from './tailWing.js';
import { panelSurface } from './body.js';
import { ghEvalAtSW } from './greenhouse.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { analyticSurface, clamp, cubicPts, curveThrough, emitRevolve, emitSurface, emitSweep, emitThickSurface, emitWing, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vDot, vLerp, vNorm, vScale, vSub } from './cad.js';

// Rear-facing surface of the dark window under the centre carrier's rolled lip.
const RAIN_LENS = { s: 2.4910, h: .4346 };

// The centre fixture is drawn in its own frame and placed where 006 and 009 triangulate its plate, lid and bolts
// (within 2 mm). Forward of the plate its casing stretches back to the tunnel roof.
const FIXTURE0 = 2.161, FIXTURE1 = 2.300, FIXTURE_AFT = .1300;
// Works on MODEL [x = w, y = h, z = s] coordinates: k runs 0 to 1 along the stretch, and at k = 1 the plate leans and grows.
function placeFixture(mesh, first, last = mesh.vertexCount, ds = 0, dh = 0) {
  const place = (x, y, z) => {
    const k = clamp((z - FIXTURE0) / (FIXTURE1 - FIXTURE0), 0, 1), lean = .195 * (y - .3633) * sstep5(.7, 1, k);
    return [x * lerp(1, 1.043, k), lerp(y, .3488 + (y - .3633) * 1.02, k) + dh, z + FIXTURE_AFT * k - lean + ds];
  };
  const P = mesh.p, N = mesh.n, e = 1e-5;
  for (let i = first; i < last; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    // Normals go through the cofactor of the map's Jacobian (columns by central differences). Ahead of the stretch the
    // map only translates and they stay as they are.
    if (z + e > FIXTURE0) {
      const J = [[e, 0, 0], [0, e, 0], [0, 0, e]].map(([a, b, c]) => vScale(vSub(place(x + a, y + b, z + c), place(x - a, y - b, z - c)), 1 / (2 * e)));
      const n = vAdd(vAdd(vScale(vCross(J[1], J[2]), N[i * 3]), vScale(vCross(J[2], J[0]), N[i * 3 + 1])), vScale(vCross(J[0], J[1]), N[i * 3 + 2]));
      const l = Math.hypot(n[0], n[1], n[2]) || 1;
      for (let j = 0; j < 3; j++) N[i * 3 + j] = n[j] / l;
    }
    [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]] = place(x, y, z);
  }
}

const pathThrough = (points) => curveThrough(points, cubicPts, true);

function addOutboardLamps(mesh) {
  // The lamp sits in the ledge of the beam under the wing: a dark carrier with a bright main strip, a slimmer strip
  // under it, one on its shoulder and two fine ribs on the top of the ledge. 006, 007 and 009 show the black ferrule at
  // each end and the light-coloured pin that runs on inboard to the diffuser.
  const rod = (a, b, x, y, r, zone, flat = 1) => {
    const path = linspace(a, b, Math.max(3, Math.ceil(Math.abs(b - a) / 0.008))).map(w => {
      const [s, , h] = lightBar(w);
      return [s + x, w, h + y];
    });
    emitSweep(mesh, path, (_, phi) => [r * Math.cos(phi), r * flat * Math.sin(phi)], { zone, nSect: 20 });
  };
  const [a, b] = [0.7105, 0.9890];
  rod(a - 0.001, b + 0.001, -0.0022, -0.0010, 0.0062, ZONE.TRIM);
  rod(a, b, 0.0012, 0.0014, 0.0050, ZONE.TAILLIGHT);
  rod(a, b, 0.0012, -0.0058, 0.0021, ZONE.TAILLIGHT);
  rod(a, b, -0.0052, 0.0040, 0.0024, ZONE.TAILLIGHT);
  rod(a + 0.004, b - 0.012, -0.0132, 0.0060, 0.0009, ZONE.TAILLIGHT);
  rod(a + 0.004, b - 0.012, -0.0168, 0.0058, 0.0009, ZONE.TAILLIGHT);
  for (const [p, q] of [[a - 0.0080, a], [b, b + 0.0105]]) rod(p, q, -0.0006, -0.0006, 0.0086, ZONE.TRIM);
  rod(0.6830, a - 0.0075, -0.0010, 0, 0.0046, ZONE.MACHINED);
}

// Thin vertical fin beneath the tunnel roof, visible edge-on in 009.
function addDiffuserFin(mesh) {
  const bottom = pathThrough([[1.565, .0905], [1.600, .0840], [1.640, .0790], [1.690, .0775], [1.777, .0830], [1.887, .0895], [1.960, .0922], [1.981, .0945]]);
  const top = pathThrough([[1.565, .0912], [1.64, .0905], [1.72, .0975], [1.80, .1205], [1.88, .1543], [1.95, .1878], [2.022, .2200]]);
  const fin = analyticSurface((u, v) => {
    const lo = bottom(u), hi = top(u), t = clamp(v, 0, 1);
    return [lerp(lo[0], hi[0], t), 0, lerp(lo[1], hi[1], t)];
  });
  emitThickSurface(mesh, fin, linspace(0, 1, 47), linspace(0, 1, 9), .0045,
    { mirror: false, zone: ZONE.CARBON });
}

// The column under the number plate. Its keel runs from the diffuser fin to the tip of the plate in 006 and 007, which see it
// from opposite sides and agree within 2 mm. 009 gives the width, 007 the line where the flank turns under.
function addPlateColumn(mesh) {
  const keel = pchipPts([[2.010, .2155], [2.040, .2262], [2.100, .2460], [2.165, .2648], [2.262, .2890], [2.362, .3115], [2.440, .3285], [2.476, .3362]]);
  const turn = pchipPts([[2.010, .2470], [2.060, .2645], [2.130, .2850], [2.200, .3050], [2.330, .3435], [2.449, .3770], [2.476, .3855]]);
  const half = pchipPts([[2.010, .0625], [2.060, .0632], [2.200, .0645], [2.440, .0645], [2.476, .0638]]);
  // Up to the lip the flank ends inside the floor skin. Behind it the flank stands free and closes against the plate's casing.
  const top = pchipPts([[2.010, .2420], [2.040, .2590], [2.060, .2685], [2.100, .2865], [2.150, .3090], [2.200, .3305], [2.250, .3482], [2.300, .3642], [2.350, .3780], [2.400, .3905], [2.476, .4130]]);
  const S1 = 2.4655, lean = .20, round = (c, r, a) => [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)];
  const section = s => {
    const w = half.eval(s), k = keel.eval(s), c = turn.eval(s), t = Math.max(top.eval(s), c + .0005);
    const slope = Math.atan2(c - k, w), rk = .0045, rc = .0060, tk = rk * Math.tan(slope / 2), tc = rc * Math.tan((Math.PI / 2 - slope) / 2);
    const pts = [], foot = [0, k + rk / Math.cos(slope) - (rk / Math.cos(slope) - rk)];
    for (const a of linspace(-Math.PI / 2, -Math.PI / 2 + slope, 6)) pts.push(round(foot, rk, a));
    const bend = [w - rc, c + tc], a0 = -Math.PI / 2 + slope, end = round(bend, rc, a0), from = pts.at(-1);
    for (const v of linspace(0, 1, 12).slice(1, -1)) pts.push([lerp(from[0], end[0], v), lerp(from[1], end[1], v)]);
    for (const a of linspace(a0, 0, 9)) pts.push(round(bend, rc, a));
    const high = Math.max(t, bend[1] + .0005);
    for (const v of linspace(0, 1, 7).slice(1)) pts.push([w, lerp(bend[1], high, v)]);
    for (const a of linspace(0, Math.PI / 2, 5).slice(1)) pts.push(round([w - .003, high], .003, a));
    pts.push([w - lerp(.016, .006, sstep5(2.40, 2.45, s)), high + .003]);
    return pts;
  };
  const n = section(2.2).length, grid = (u, j) => {
    const body = u <= 1, s = body ? lerp(2.012, S1, u) : S1, loop = section(s), [w, h] = loop[j], aft = s + lean * (h - .3362) * sstep5(2.30, S1, s);
    if (body) return [aft, w, h];
    // A 3 mm edge, then the face that closes the casing round the back of the plate.
    const v = u - 1, a = clamp(v * 2, 0, 1) * Math.PI / 2, inward = .003 * (1 - Math.cos(a)) + lerp(.021, .003, sstep5(.370, .404, h)) * clamp(v * 2 - 1, 0, 1), m = [0, .395];
    const d = Math.hypot(w - m[0], h - m[1]), k = 1 - inward / Math.max(d, .03);
    return [aft + .003 * Math.sin(a) - .010 * clamp(v * 2 - 1, 0, 1) ** 2, lerp(m[0], w, k), lerp(m[1], h, k)];
  };
  const us = [...linspace(0, 1, 40), ...linspace(1, 1.5, 6).slice(1), ...linspace(1.5, 2, 4).slice(1)];
  const start = mesh.vertexCount, first = mesh.i.length;
  const points = us.map(u => Array.from({ length: n }, (_, j) => grid(u, j)));
  const normal = (i, j) => {
    const row = points[i], du = vSub(points[Math.min(i + 1, us.length - 1)][j], points[Math.max(i - 1, 0)][j]);
    const dv = j === 0 ? [row[1][0] - row[0][0], 2 * row[1][1], 0] : vSub(row[Math.min(j + 1, n - 1)], row[j - 1]);
    return vNorm(vCross(dv, du));
  };
  const ids = points.map((row, i) => row.map((p, j) => mesh.v(p, normal(i, j), ZONE.CARBON, .80)));
  for (let i = 1; i < us.length; i++) for (let j = 1; j < n; j++) {
    mesh.tri(ids[i - 1][j - 1], ids[i - 1][j], ids[i][j]);
    mesh.tri(ids[i - 1][j - 1], ids[i][j], ids[i][j - 1]);
  }
  mesh.mirrorRange(start, first);
}

function addRearFixture(mesh) {
  const start = mesh.vertexCount;
  // The recessed metal plate has a rectangular brow and a rounded shield-
  // shaped underside. The back of the pocket is 28 mm ahead of its rim.
  const perimeter = pathThrough([[0, .443], [.026, .443], [.048, .443], [.056, .4426],
    [.0602, .4408], [.0620, .4373], [.0623, .432], [.062, .418], [.0611, .411],
    [.0577, .404], [.050, .395], [.036, .382], [.023, .372], [.011, .3653], [0, .3633]]);
  // 004 resolves the forward slope of the lower lip in profile. 009
  // resolves the height and width of the shield. The cap clears the plate.
  const faceS = h => 2.359 + .225 * (h - .3633);
  // A flat rim, broad along the top and the sides and thin down the diagonals, round a deep pocket with crisp edges (009).
  const pocket = pathThrough([[0, .4348], [.022, .4348], [.0420, .4348], [.0462, .4343], [.0490, .4324], [.0503, .4290], [.0507, .4220],
    [.0507, .4130], [.0500, .4040], [.0478, .3976], [.0430, .3915], [.0335, .3828], [.0215, .3742], [.0105, .3674], [0, .3652]]);
  const bed = pathThrough([[0, .4318], [.020, .4318], [.0380, .4318], [.0424, .4310], [.0450, .4290], [.0460, .4250], [.0462, .4190],
    [.0461, .4120], [.0452, .4050], [.0425, .3990], [.0375, .3935], [.0285, .3855], [.0180, .3770], [.0090, .3712], [0, .3692]]);
  // The bed lies 31 mm deep under the brow, turns up to the sides where the two side bolts face inward, and steps up to the bolt at the tip.
  const bedDepth = (w, h) => {
    const x = Math.abs(w) - .0285, side = .655 * .5 * (x + Math.sqrt(x * x + 1.1e-4));
    const up = sstep5(.374, .420, h);
    return lerp(.0170, .0325, up) - side * .9 * up;
  };
  const rim = linspace(0, 1, 91), blend = (a, b, k) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k)];
  const onPlate = (loop, depth) => (u, v) => { const [w, h] = loop(u, v); return [faceS(h) - depth(u, v, w, h), w, h]; };
  const band = (loop, depth, vs, zone, ao) => emitSurface(mesh, analyticSurface(onPlate(loop, depth)), rim, vs, { zone, ao, flip: true });
  const outer = (u, k = 1) => { const [w, h] = perimeter(u); return [w * k, .406 + (h - .406) * k]; };
  band((u, v) => outer(u, lerp(.97, 1, clamp(v * 2, 0, 1))), (u, v) => lerp(.030, .0012, clamp(v, 0, 1)), linspace(0, 1, 7), (_u, v) => v < .7 ? ZONE.CARBON : ZONE.MACHINED, .85);
  band((u, v) => outer(u, lerp(1, .984, 1 - Math.cos(v * Math.PI / 2))), (u, v) => .0012 * (1 - Math.sin(v * Math.PI / 2)), linspace(0, 1, 6), ZONE.MACHINED, .95);
  band((u, v) => blend(outer(u, .984), pocket(u), v), () => 0, linspace(0, 1, 5), ZONE.MACHINED, .96);
  band((u, v) => blend(pocket(u), bed(u), .10 * (1 - Math.cos(v * Math.PI / 2))), (u, v) => .0008 * Math.sin(v * Math.PI / 2), linspace(0, 1, 5), ZONE.MACHINED, .92);
  band((u, v) => { const t = clamp(v, 0, 1); return blend(pocket(u), bed(u), .10 + .90 * t ** 1.5); }, (u, v, w, h) => lerp(.0008, bedDepth(...bed(u)), 1 - (1 - clamp(v, 0, 1)) ** 1.6), linspace(0, 1, 13), ZONE.MACHINED, (u, v) => lerp(.82, .55, v));
  band((u, v) => blend(bed(u), [0, .404], v), (u, v, w, h) => bedDepth(w, h), linspace(0, .9985, 22), ZONE.MACHINED, .58);
  const seats = [.0365, 0].map(w => {
    const h = w ? .4094 : .3784;
    return [w, h, w ? .0072 : .0078, faceS(h) - bedDepth(w, h), w ? -.58 : 0];
  });

  // 006 looks along a top edge from the two forward corners to the rim.
  // 007 sees the other side and the gap above. The blue paddock car shows
  // a narrow carbon casing here. Its hidden foot seats on the tunnel roof.
  const housing = pathThrough([
    // station, half width, bottom and top of each transverse section
    [2.161, .042, .303, .440], [2.173, .046, .305, .447],
    [2.179, .0475, .308, .448], [2.208, .049, .316, .448],
    [2.259, .053, .335, .449], [2.296, .056, .353, .450],
    [2.318, .0575, .360, .449], [faceS(.406) - .030, .0623 * .95, .365435, .44115],
  ]);
  const casing = analyticSurface((u, t) => {
    const [w, h] = perimeter(u), [s, width, low, high] = housing(t);
    const y = lerp(low, high, (h - .3633) / (.443 - .3633));
    return [s + .225 * (y - .406) * sstep5(.70, 1, t), w * width / .0623, y];
  });
  emitSurface(mesh, casing, rim, linspace(0, 1, 45), { zone: ZONE.CARBON, ao: .76, flip: true });
  const vs = mesh.vertexCount, ix = mesh.i.length, forward = [-1, 0, 0];
  const centre = mesh.v([2.161, 0, .376], forward, ZONE.CARBON, .65);
  const back = rim.map(u => mesh.v(casing.frame(u, 0).p, forward, ZONE.CARBON, .65));
  for (let i = 1; i < back.length; i++) mesh.tri(centre, back[i - 1], back[i]);
  mesh.mirrorRange(vs, ix);

  const lid = analyticSurface((t, v) => {
    const end = 2.3838 - .0036 * v ** 6;
    const s = lerp(2.176 + .001 * v ** 6, end, t);
    return [s, v * lerp(.048, .061, t), lerp(.4486, .4518, t) - .0007 * v ** 4];
  });
  emitThickSurface(mesh, lid, linspace(0, 1, 30), linspace(0, 1, 21), .0026,
    { zone: ZONE.CARBON, capV0: false });
  const cheek = analyticSurface((t, v) => {
    const [s, w, h] = lid.frame(t, .985).p;
    return [s, w, h + v * (.0125 * (1 - clamp(t, 0, 1)) ** 1.3 + .0009)];
  });
  emitThickSurface(mesh, cheek, linspace(0, 1, 28), linspace(0, 1, 5), .0022, { zone: ZONE.CARBON });
  emitSweep(mesh, [[2.1759, .0447, .4420], [2.1773, .0456, .4604]],
    (_, a) => [.0010 * Math.cos(a), .0012 * Math.sin(a)], { zone: ZONE.MACHINED, nSect: 14 });

  // 009 and the dry Goodwood car show a dark horizontal face below the
  // lip. Its use as the wet safety optic is inferred from that housing.
  const bar = (halfWidth, offset, height, depth, zone, exponent) => {
    const stations = linspace(-1, 1, 43).map(v => [
      2.3802 + offset - .002 * v ** 6, halfWidth * v, .4474 - .00055 * v ** 4,
    ]);
    const profile = x => Math.sign(x) * Math.abs(x) ** exponent;
    emitSweep(mesh, stations, (_, a) => [height * profile(Math.cos(a)), depth * profile(Math.sin(a))],
      { mirror: false, zone, nSect: 20 });
  };
  bar(.0603, -.0162, .0046, .0148, ZONE.TRIM, .45);
  bar(.0560, -.0050, .0020, .0022, ZONE.RAINLIGHT, .80);

  function bolt(center, r, yaw, recessed) {
    const profile = [{ r: r, a: -.004 }, { r, a: 0 }, { r: .92 * r, a: .0009, sharp: true }];
    if (recessed) profile.push({ r: .70 * r, a: .0009, sharp: true }, { r: .65 * r, a: -.0022, zone: ZONE.METAL },
      { r: .49 * r, a: -.0022, sharp: true, zone: ZONE.METAL }, { r: .47 * r, a: -.0004, sharp: true });
    profile.push({ r: 0, a: recessed ? -.0004 : .0009 });
    emitRevolve(mesh, center, 's', profile, 32, { zone: ZONE.MACHINED, closedProfile: false, squishFn(p, n) {
      const s = p[0] - center[0], w = p[1] - center[1], c = Math.cos(yaw), sn = Math.sin(yaw);
      p[0] = center[0] + s * c - w * sn; p[1] = center[1] + s * sn + w * c;
      const ns = n[0], nw = n[1]; n[0] = c * ns - sn * nw; n[1] = sn * ns + c * nw;
    } });
  }
  for (const [w, h, r, station, yaw] of seats) {
    if (w === 0) emitRevolve(mesh, [station + .0004, 0, h], 's', [{ r: .0094, a: 0 }, { r: .0076, a: 0 }], 32, { zone: ZONE.TRIM, closedProfile: false });
    bolt([station + (w ? .0011 : .0016), w, h], r, yaw, w === 0);
    if (w) bolt([station + .0007, -w, h], r, -yaw, false);
  }

  const strap = mesh.vertexCount;
  // The red loop is edge-on in 009. Both quarter photographs see through it.
  const loop = pathThrough([[2.304, 0, .350], [2.288, 0, .347], [2.283, 0, .341], [2.282, 0, .329],
    [2.285, 0, .318], [2.294, 0, .312], [2.312, 0, .312], [2.319, 0, .317],
    [2.325, 0, .344], [2.325, 0, .354], [2.314, 0, .356], [2.304, 0, .350]]);
  const flat = x => Math.sign(x) * Math.abs(x) ** .50;
  emitSweep(mesh, linspace(0, 1, 64).map(loop), (_, p) => [.0042 * flat(Math.cos(p)), .0018 * flat(Math.sin(p))],
    { zone: ZONE.TOWSTRAP, mirror: false, nSect: 16, refUp: [0, 1, 0], capStart: false, capEnd: false });
  placeFixture(mesh, start, strap);
  placeFixture(mesh, strap, mesh.vertexCount, -.0090, -.0060);
}

// Nearest point of the painted skins to a place near the tail, with the outward normal there.
// Newton starts from the nearest of a seed grid over the aft fifth of each panel, sampled once per panel.
const SKIN_SEEDS = new Map();
function skinNear(target) {
  let hit = null, best = Infinity;
  for (const name of ['clam', 'fenderR']) {
    const surf = panelSurface(name), [u0, u1, v0, v1] = surf.domain;
    let seeds = SKIN_SEEDS.get(name);
    if (!seeds) {
      seeds = [];
      for (const a of linspace(lerp(u0, u1, 0.80), u1, 22)) for (const b of linspace(v0, v1, 46)) seeds.push([a, b, surf.frame(a, b).p]);
      SKIN_SEEDS.set(name, seeds);
    }
    let u = 0, v = 0, near = Infinity;
    for (const [a, b, p] of seeds) {
      const d = Math.hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]);
      if (d < near) { near = d; u = a; v = b; }
    }
    let f = surf.frame(u, v);
    for (let k = 0; k < 7; k++) {
      const e = vSub(target, f.p), a = vDot(f.su, f.su), b = vDot(f.su, f.sv), c = vDot(f.sv, f.sv);
      const x = vDot(f.su, e), y = vDot(f.sv, e), det = a * c - b * b;
      if (Math.abs(det) < 1e-12) break;
      u = clamp(u + (x * c - y * b) / det, u0, u1); v = clamp(v + (y * a - x * b) / det, v0, v1);
      f = surf.frame(u, v);
    }
    near = Math.hypot(...vSub(f.p, target));
    if (near < best) { best = near; hit = f; }
  }
  return hit;
}

// Rim of the opening behind the rear wheel, triangulated from 006, 007, 008 and 009: along under the deck, around the
// corner, down the flank of the fender, around again and in along the sill to the diffuser.
const RIM = [[2.2214, 0.2050, 0.6117], [2.2214, 0.2400, 0.6178], [2.2206, 0.2850, 0.6205], [2.2175, 0.3600, 0.6247],
  [2.2130, 0.4500, 0.6278], [2.2073, 0.5500, 0.6285], [2.2030, 0.6300, 0.6263], [2.1996, 0.7000, 0.6236], [2.1936, 0.7600, 0.6212], [2.1891, 0.8200, 0.6183], [2.1850, 0.8650, 0.6157], [2.1826, 0.8861, 0.6138], [2.1788, 0.9106, 0.6105], [2.1732, 0.9343, 0.6049], [2.1664, 0.9563, 0.5953], [2.1590, 0.9735, 0.5791], [2.1509, 0.9815, 0.5569],
  [2.1426, 0.9850, 0.5336], [2.1342, 0.9876, 0.5102], [2.1253, 0.9896, 0.4869], [2.1154, 0.9919, 0.4641], [2.1092, 0.9911, 0.4400], [2.1064, 0.9834, 0.4167], [2.1054, 0.9630, 0.4033], [2.1057, 0.9113, 0.3928], [2.1065, 0.8597, 0.3822], [2.1076, 0.8082, 0.3714], [2.1090, 0.7566, 0.3609], [2.1108, 0.7049, 0.3508], [2.1110, 0.6960, 0.3490]];

// The shell inside the tail of the rear fender: a smooth inner skin from the rim forward to the wheel arch, closed at
// the sill by a thin tray. Outboard it starts inside the painted skin's own rolled edge, so the rim is one 3.6 mm bead;
// inboard of SILL_PAINT the sill is bare carbon with a 1.7 mm edge (008, 009).
const SILL_PAINT = 0.905;
function addTailShell(mesh) {
  const rim = pathThrough(RIM), depths = 9, eps = 1e-3;
  let cut = 0.6, low = 1;
  for (let k = 0; k < 40; k++) { const m = (cut + low) / 2; if (rim(m)[2] > 0.5 || rim(m)[1] > SILL_PAINT) cut = m; else low = m; }
  const build = (us, free) => us.map(u => {
    const p = rim(u), a = rim(Math.max(0, u - eps)), b = rim(Math.min(1, u + eps));
    const tangent = vNorm(vSub(b, a)), out = vNorm([0, -tangent[2], tangent[1]]);
    const outward = out[1] * (p[1] - 0.80) + out[2] * (p[2] - 0.50) < 0 ? vScale(out, -1) : out;
    const reach = p[1] < 0.80 ? (p[2] < 0.5 ? 0.116 : 0.095)
      : lerp(0.116, lerp(0.095, 0.180, sstep5(0.78, 0.96, p[1])), sstep5(0.42, 0.58, p[2]));
    const inset = lerp(0.0032, 0.0004, free), wall = lerp(0.0021, 0.0017, free);
    const base = linspace(0, 1, depths).map(q => {
      const at = [p[0] - lerp(0.0030, 0.0010, free) - reach * q, p[1], p[2] + 0.070 * reach * q];
      // the tray rises forward from the sill: its front edge is 7 to 9 mm above the rim (008 x 009)
      const sill = free === 1 ? 1 : p[2] > 0.45 ? 0 : 1 - sstep5(0.940, 0.972, p[1]);
      if (sill === 1) return { p: at, n: outward };
      // Follow the paint forward: keep the height or the breadth of the rim, whichever the skin is steeper to.
      const f = skinNear([at[0], at[1], at[2] + (p[2] > 0.5 && p[1] < 0.95 ? 0.5 * reach * q : 0.10 * reach * q)]);
      const n = vDot(f.n, outward) < 0 ? vScale(f.n, -1) : f.n;
      return { p: vLerp(f.p, at, sill), n: vNorm(vLerp(n, outward, sill)) };
    });
    const t = linspace(0, 1, depths);
    const px = [0, 1, 2].map(j => pchipPts(base.map((k, i) => [t[i], k.p[j]])));
    const nx = [0, 1, 2].map(j => pchipPts(base.map((k, i) => [t[i], k.n[j]])));
    const at = (q, d) => {
      const n = vNorm(nx.map(c => c.eval(q)));
      return vSub(px.map(c => c.eval(q)), vScale(n, d + lerp(0.0020 * q, 0, free)));
    };
    const r = wall / 2, mid = inset + r, ring = [];
    const qs = linspace(0, 1, 26).map(x => x ** 1.25);
    ring.push(at(0, mid - r));
    ring.push(...qs.slice(1).map(q => at(q, mid - r)));
    ring.push(...linspace(0, Math.PI, 7).slice(1, -1).map(g => vAdd(at(1, mid - r * Math.cos(g)), [-r * Math.sin(g), 0, 0])));
    ring.push(...[...qs].reverse().map(q => at(q, mid + r)));
    ring.push(...linspace(0, Math.PI, 11).slice(1).map(g => vAdd(at(0, mid + r * Math.cos(g)), [r * Math.sin(g), 0, 0])));
    return { ring, te: ring[0], le: ring[26] };
  });
  for (const sections of [build(linspace(0, cut, 74), 0), build(linspace(cut, 1, 22), 1)]) {
  const from = mesh.vertexCount;
  emitWing(mesh, sections, { zone: ZONE.PAINT });
  // Bare carbon under the deck and inboard on the sill; the painted corner lies in the shade of the fender.
  const M = sections[0].ring.length;
  const side = mesh.vertexCount - from >> 1;
  sections.forEach((section, i) => {
    const [, w, h] = section.te, carbon = h > 0.5 ? w < 0.955 : w < SILL_PAINT - 1e-4;
    for (let k = 0; k < M; k++) for (const o of [0, side]) {
      const id = from + o + i * M + k;
      if (carbon) mesh.zone[id] = ZONE.CARBON;
      mesh.ao[id] = Math.min(mesh.ao[id], 0.45);
    }
  });
  }
}

// Rolled lip of the carbon tail between the two decks, and the skin that returns forward under it.
function addTailLip(mesh) {
  const at = w => {
    const p = ghEvalAtSW(GH_S1, w).p, a = ghEvalAtSW(GH_S1, Math.max(0, w - 0.002)).p, b = ghEvalAtSW(GH_S1, w + 0.002).p;
    const n = w < 0.001 ? [0, 0, 1] : vNorm([0, a[2] - b[2], b[1] - a[1]]);
    return { p: [GH_S1, w, p[2]], n };
  };
  const edge = greenhouseEdge(GH_S1).w, r = 0.0012;
  const point = (w, v) => {
    const f = at(clamp(w, 0, edge)), x = clamp(v, 0, 2);
    const g = Math.PI * Math.min(1, x), run = Math.max(0, x - 1);
    const drop = r * (1 - Math.cos(g)) + 0.004 * run;
    return [f.p[0] + r * Math.sin(g) - 0.070 * run, f.p[1] - f.n[1] * drop, f.p[2] - f.n[2] * drop + 0.022 * run];
  };
  const widths = [...linspace(0, edge, 73)], across = [...linspace(0, 1, 10), ...linspace(1, 2, 9).slice(1)];
  emitSurface(mesh, analyticSurface(point, 1e-4, 1e-3), widths, across, { flip: true, zone: ZONE.CARBON });
  // Wall that closes the outer end, between the skin's edge and the return.
  const wall = analyticSurface((run, t) => {
    const low = point(edge, 1 + clamp(run, 0, 1)), high = greenhouseEdge(low[0]);
    return [low[0], lerp(high.w, low[1], clamp(t, 0, 1)), lerp(high.h, low[2], clamp(t, 0, 1))];
  }, 1e-3, 1e-3);
  emitSurface(mesh, wall, linspace(0, 1, 9), [0, .5, 1], { flip: true, zone: ZONE.CARBON, ao: .8 });
}

// Small actuator on the left of the bay under the tail: a cylinder between two eyes, clamped to a flat bar. Only on that
// side. 009 and 007 triangulate its eyes, clamps and bar within 4 mm.
function addBayActuator(mesh) {
  const S = 2.226, one = { mirror: false };
  const turned = (a, b, rows, zone, nSect = 20) => {
    // rows: [fraction along, radius]
    const ends = [];
    for (const [f, r] of rows) ends.push({ p: vLerp(a, b, f), r });
    emitSweep(mesh, ends.map(e => e.p), (u, g) => {
      const x = u * (ends.length - 1), i = Math.min(ends.length - 2, Math.floor(x)), r = lerp(ends[i].r, ends[i + 1].r, x - i);
      return [r * Math.cos(g), r * Math.sin(g)];
    }, { ...one, zone, nSect });
  };
  const rod = (a, b, r, zone = ZONE.METAL) => {
    const l = Math.hypot(...vSub(b, a)), e = Math.min(.3, .25 * r / l);
    turned(a, b, [[0, r * .72], [e, r * .95], [2 * e, r], [1 - 2 * e, r], [1 - e, r * .95], [1, r * .72]], zone, 16);
  };
  const block = (w0, w1, h0, h1, s0, s1, zone = ZONE.METAL) => {
    const W = (w1 - w0) / 2, D = (s1 - s0) / 2, c = [(s0 + s1) / 2, (w0 + w1) / 2], sq = v => Math.sign(v) * Math.abs(v) ** .16;
    const l = h1 - h0, e = .0004;
    emitWing(mesh, [[h0, .94], [h0 + e, 1], [h0 + l / 2, 1], [h1 - e, 1], [h1, .94]].map(([h, k]) => {
      const ring = linspace(0, 2 * Math.PI, 33).map(g => [c[0] + D * k * sq(Math.cos(g)), c[1] + W * k * sq(Math.sin(g)), h]);
      return { ring, te: ring[0], le: ring[16] };
    }), { zone, mirror: false });
  };
  const eye = (w, h) => emitRevolve(mesh, [S + .0012, w, h], 's', [{ r: .0014, a: -.0030 }, { r: .0040, a: -.0030, sharp: true }, { r: .0043, a: -.0025 },
    { r: .0043, a: .0016 }, { r: .0039, a: .0022, sharp: true }, { r: .0020, a: .0022, sharp: true }, { r: .0014, a: .0016 }, { r: .0014, a: -.0030 }], 28, { zone: ZONE.METAL });
  // cylinder, collar, cap and the tapered pin on it
  turned([S - .0060, -.1300, .4370], [S - .0060, -.1300, .5150], [[0, .0030], [.006, .0039], [.5, .0039], [.994, .0039], [1, .0030]], ZONE.METAL, 24);
  turned([S - .0040, -.1311, .5150], [S - .0040, -.1311, .5340], [[0, .0050], [.02, .0062], [.5, .0062], [.55, .0066], [.98, .0066], [1, .0056]], ZONE.METAL, 28);
  turned([S - .0040, -.1307, .5347], [S - .0040, -.1307, .5489], [[0, .0068], [.03, .0075], [.5, .0075], [.97, .0075], [1, .0066]], ZONE.METAL, 32);
  turned([S - .0040, -.1318, .5489], [S - .0040, -.1326, .5640], [[0, .0021], [.5, .0018], [.85, .0011], [1, .0003]], ZONE.METAL, 14);
  eye(-.1327, .5268); eye(-.1328, .4388);
  rod([S, -.1322, .5228], [S, -.1322, .5060], .0019); rod([S, -.1322, .4425], [S - .003, -.1312, .4600], .0020);
  // clamps and bar
  rod([S, -.1295, .5202], [S, -.1062, .5202], .0019); rod([S, -.1295, .4452], [S, -.1062, .4452], .0019);
  rod([S - .002, -.1186, .5258], [S - .002, -.1064, .5258], .0013);
  for (const h of [.5202, .4452]) block(-.1112, -.1064, h - .0026, h + .0026, S - .0030, S + .0026);
  const bar = (h0, h1) => block(-.1186, -.1066, h0, h1, S - .0075, S);
  bar(.4187, .4418); bar(.4486, .5148); block(-.1104, -.1066, .4410, .4494, S - .0075, S); block(-.1104, -.1066, .5140, .5172, S - .0075, S);
  block(-.1157, -.1079, .4104, .4189, S - .0062, S - .0012);
  // pins beside the cap
  rod([S - .010, -.1570, .5405], [S - .010, -.1452, .5405], .0022); rod([S - .010, -.1192, .5405], [S - .010, -.1096, .5405], .0022);
  block(-.1084, -.1010, .5376, .5436, S - .0135, S - .0065); block(-.1600, -.1565, .5380, .5760, S - .014, S - .006);
  // dark carrier behind it, tied to the casing of the plate
  block(-.1370, -.1050, .4200, .5560, S - .030, S - .0100, ZONE.TRIM);
  block(-.1600, -.1040, .5330, .5480, S - .030, S - .0120, ZONE.TRIM);
  block(-.1250, -.0300, .4190, .4330, S - .032, S - .0110, ZONE.TRIM);
}

function addRear(mesh) {
  addFloor(mesh);
  addDiffuserFin(mesh);
  addPlateColumn(mesh);
  addRearFixture(mesh);
  addBayActuator(mesh);
  addTailShell(mesh);
  addTailLip(mesh);
  addTailWing(mesh);
  addOutboardLamps(mesh);
}

const resetRearCaches = () => SKIN_SEEDS.clear();

export { addRear, RAIN_LENS, resetRearCaches };
