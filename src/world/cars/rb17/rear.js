// Floor, central rear fixture, wraparound wing and light signatures.
import { ZONE } from '../../carslot.js';
import { addFloor, floorRail } from './floor.js';
import { addTailWing, lightBar, loft } from './tailWing.js';
import { panelFaces, panelSurface } from './body.js';
import { ghEvalAtSW, deckCourses } from './greenhouse.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { analyticSurface, clamp, cubicPts, emitRevolve, emitRows, emitSurface, emitSweep, emitThickSurface, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLerp, vNorm, vScale, vSub, chordLengths } from './cad.js';

// Rear-facing surface of the dark window under the centre carrier's rolled lip.
const RAIN_LENS = { s: 2.4910, h: .4346 };

function pathThrough(points) {
  const t = chordLengths(points);
  const last = t.at(-1);
  const curves = points[0].map((_, j) => cubicPts(points.map((p, i) => [t[i] / last, p[j]])));
  return u => curves.map(curve => curve.eval(clamp(u, 0, 1)));
}

function addOutboardLamps(mesh) {
  // One lens between turned ferrules. A machined boss carries the inner end
  // of the lamp across the last few millimetres to the diffuser skin.
  const tube = (sections, zone) => {
    const along = vNorm(vSub(lightBar(.99), lightBar(.71)));
    const aft = vNorm(vCross(along, [0, 0, 1])), up = vCross(aft, along);
    const rows = sections.map(([w, r]) => linspace(0, 2 * Math.PI, 25).map(a =>
      vAdd(lightBar(w), vAdd(vScale(up, r * Math.cos(a)), vScale(aft, r * Math.sin(a))))));
    loft(mesh, rows, { zone, convex: true });
  };
  tube([[.7095, .00465], [.9905, .00465]], ZONE.TAILLIGHT);
  for (const [w, sign] of [[.7097, -1], [.9903, 1]]) {
    tube([[w, .0051], [w + sign * .0002, .0055], [w + sign * .00065, .00575],
      [w + sign * .0083, .00575], [w + sign * .0088, .0051]], ZONE.TRIM);
  }
  tube([[.674, .0041], [.682, .00415], [.689, .00445], [.696, .0045], [.7013, .0045]], ZONE.MACHINED);
}

// The thin centre strake follows the underside of the growing tunnel.
// It runs into the first 10 mm of the V-shaped carrier.
function addDiffuserFin(mesh) {
  const floor = floorRail(0)[2];
  // Start the radiused edge where it clears the tunnel roof. The top
  // corners of the blade follow the same roof rail into the diffuser.
  const bottom = pathThrough([[1.565, .0889], [1.600, .0840], [1.640, .0790], [1.690, .0775],
    [1.777, .0830], [1.887, .0895], [1.960, .0922], [1.981, .0945]]);
  const rows = linspace(0, 1, 25).map(u => {
    const [x, y] = bottom(u), aft = x + .041 * sstep5(1.90, 1.981, x);
    const roof = floor.eval(aft) + .0006;
    const r = Math.min(.00225, .51 * (roof - y));
    const round = linspace(-Math.PI / 2, Math.PI / 2, 9).map(a => [x, r * Math.sin(a), y + r * (1 - Math.cos(a))]);
    const inset = Math.min(.0003, .17 * (roof - y));
    const bevel = sign => [lerp(aft, x, inset / (roof - y)), sign * r, roof - inset];
    const top = sign => [aft, sign * (r - inset), roof];
    return [[aft, 0, roof], top(-1), bevel(-1), ...round, bevel(1), top(1), [aft, 0, roof]];
  });
  loft(mesh, rows, { mirror: false, convex: true });
}

// The keel and the turn up onto each flank come from 006 and 007. The
// closing surface follows the floor all the way to its end, then curls up
// under the shield. Reverse rake leaves room for the machined recess.
function addPlateColumn(mesh) {
  const keel = cubicPts([[2.010, .2155], [2.040, .2262], [2.100, .2460], [2.165, .2648],
    [2.262, .2890], [2.362, .3115], [2.440, .3285], [2.476, .3362]]);
  const turn = cubicPts([[2.010, .2470], [2.060, .2645], [2.130, .2850], [2.200, .3050],
    [2.330, .3435], [2.449, .3770], [2.476, .3855]]);
  const roof = floorRail(0)[2], [, width, high] = floorRail(1);
  const section = s => {
    const w = lerp(.0625, .0645, sstep5(2.010, 2.20, s)), k = keel.eval(s);
    const t = Math.min(s, 2.365), free = sstep5(2.316, 2.393, s);
    const crown = lerp(roof.eval(t), .346 + .39 * (s - 2.365), free);
    const rise = lerp((high.eval(t) - roof.eval(t)) * (w / width.eval(t)) ** 2, .020, free);
    const top = x => crown + rise * (x / w) ** 2;
    const knee = Math.min(turn.eval(s), top(w) - .006);
    const v = x => Math.hypot(.0024, x) - .0024;
    const lo = x => Math.min(k + (knee - k) * v(x) / v(w), top(x) - .0015);
    const point = (x, h) => {
      const aft = sstep5(2.348, 2.465, s);
      const recess = .033 * sstep5(.347, .377, h) * sstep5(.059, .030, Math.abs(x));
      const roll = Math.max(0, s - 2.452) / .013;
      return [s + (.017 - recess + .06 * (h - .334)) * aft, x * (1 - .027 * roll ** 2), h + .011 * roll ** 3];
    };
    const r = .003, x0 = w - r;
    const mid = (lo(w) + top(w)) / 2;
    const edge = (f, sign) => {
      const a = f(x0), b = f(w) + sign * .0017;
      const samples = [.000, .001, .0025, .0045, ...linspace(.008, x0, 5)];
      const row = samples.map(x => point(x, f(x)));
      for (const q of linspace(0, Math.PI / 2, 6).slice(1)) {
        row.push(point(x0 + r * Math.sin(q), lerp(a, f(w), Math.sin(q)) + sign * .0017 * (1 - Math.cos(q))));
      }
      for (const q of [.5, 1]) row.push(point(w + .0004 * q * (2 - q), lerp(b, mid, q)));
      const left = row.slice(1).map(([s, w, h]) => [s, -w, h]).reverse();
      return [...left, ...row];
    };
    return [...edge(lo, 1), ...edge(top, -1).reverse().slice(1)];
  };
  const stations = [...linspace(2.012, 2.452, 17), ...linspace(2.454, 2.465, 7)];
  loft(mesh, stations.map(section), { mirror: false });
}

// The rear carrier tapers to a rolled, machined shield. Model the recess
// from the same perimeter as the casing, including its return behind both
// side bolts. Heights and depths are in the car frame throughout.
function addRearFixture(mesh) {
  const outline = points => {
    const curve = pathThrough(points);
    return u => {
      const [w, h] = curve(u);
      return [u <= 0 || u >= 1 ? 0 : w, h];
    };
  };
  const perimeter = outline([[0, .4302], [.027, .4302], [.050, .4302], [.058, .4298],
    [.0625, .4280], [.0645, .4244], [.0648, .4190], [.0645, .4045], [.0636, .3973],
    [.0600, .3903], [.0520, .3810], [.0375, .3679], [.024, .3578], [.011, .3510], [0, .3488]]);
  const pocket = outline([[0, .4214], [.023, .4214], [.0435, .4214], [.048, .4209],
    [.051, .4191], [.0524, .4156], [.0528, .4087], [.0528, .3995], [.0521, .3903],
    [.0497, .3838], [.0447, .3775], [.0348, .3687], [.0224, .3599], [.0109, .3532], [0, .3509]]);
  const bed = outline([[0, .4184], [.021, .4184], [.0395, .4184], [.0440, .4177],
    [.0468, .4156], [.0478, .4116], [.048, .4056], [.0478, .3985], [.047, .3914],
    [.0441, .3852], [.039, .3796], [.0297, .3714], [.0188, .3630], [.0094, .3570], [0, .3548]]);
  const faceS = h => 2.4893 + .038 * (h - .3488);
  const bedDepth = (w, h) => {
    const side = .5 * (Math.abs(w) - .019 + Math.hypot(Math.abs(w) - .019, .006));
    return .004 + sstep5(.362, .410, h) * (.0275 - .87 * side);
  };
  const rim = linspace(0, 1, 43);
  const blend = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
  const outer = (u, k) => {
    const [w, h] = perimeter(u);
    return [w * k, .392 + (h - .392) * k];
  };
  const back = (u, t) => outer(u, lerp(.976, 1, sstep5(0, 1, t)));
  const flange = (u, t) => {
    const [w, h] = back(u, t);
    return [faceS(h) - lerp(.038, .0012, t), w, h];
  };

  // The sides of the carbon casing narrow as they run forward into the
  // exit. Continue its skin under the rear flange without an open seam.
  const housing = pathThrough([[2.161, .042, .303, .440], [2.184, .046, .303, .446],
    [2.205, .048, .305, .446], [2.252, .050, .311, .445], [2.351, .055, .324, .442],
    [2.423, .058, .337, .439], [2.439, .060, .345, .437], [2.453, .0633, .350, .4293]]);
  const casing = analyticSurface((u, t) => {
    const [w, h] = perimeter(u), [s, width, low, high] = housing(t);
    const p = [s, w * width / .0648, lerp(low, high, (h - .3488) / .0814)];
    const end = flange(u, 0);
    const finish = [2.453, w * .0633 / .0648, lerp(.350, .4293, (h - .3488) / .0814)];
    return vAdd(p, vScale(vSub(end, finish), sstep5(.82, 1, t)));
  });
  emitSurface(mesh, casing, rim, [...linspace(0, .8, 9), ...linspace(.849, 1, 6)], { zone: ZONE.CARBON, ao: .76, flip: true });
  const start = mesh.vertexCount, first = mesh.i.length, forward = [-1, 0, 0];
  const centre = mesh.v([2.161, 0, .376], forward, ZONE.CARBON, .65);
  const outlineIds = rim.map(u => mesh.v(casing.frame(u, 0).p, forward, ZONE.CARBON, .65));
  for (let i = 1; i < rim.length; i++) mesh.tri(centre, outlineIds[i - 1], outlineIds[i]);
  mesh.mirrorRange(start, first);
  const run = (surface, ts, zone, ao) => emitSurface(mesh, analyticSurface(surface), rim, ts, { zone, ao, flip: true });
  run(flange, linspace(0, .8, 4), ZONE.CARBON, .82);
  run(flange, [.8, .9, 1], ZONE.MACHINED, .92);
  const band = (loop, depth, vs, ao) => run((u, v) => {
    const [w, h] = loop(u, v);
    return [faceS(h) - depth(u, v), w, h];
  }, vs, ZONE.MACHINED, ao);
  band((u, v) => outer(u, lerp(1, .984, 1 - Math.cos(v * Math.PI / 2))),
    (_, v) => .0012 * (1 - Math.sin(v * Math.PI / 2)), linspace(0, 1, 6), .95);
  band((u, v) => blend(outer(u, .984), pocket(u), v), () => 0, [0, 1], .96);
  band((u, v) => blend(pocket(u), bed(u), .10 * (1 - Math.cos(v * Math.PI / 2))),
    (_, v) => .0008 * Math.sin(v * Math.PI / 2), linspace(0, 1, 5), .92);
  band((u, v) => blend(pocket(u), bed(u), .10 + .90 * clamp(v, 0, 1) ** 1.5),
    (u, v) => lerp(.0008, bedDepth(...bed(u)), 1 - (1 - clamp(v, 0, 1)) ** 1.6),
    linspace(0, 1, 7), (_, v) => lerp(.82, .55, v));

  // Collapse the last row to a single, smooth point in the bed.
  const centreBed = .390;
  const bowl = analyticSurface((u, t) => {
    const [w, h] = blend(bed(u), [0, centreBed], t);
    return [faceS(h) - bedDepth(w, h), w, h];
  });
  const seat = { frame(u, t) {
    if (t < 1) return bowl.frame(u, t);
    return { p: [faceS(centreBed) - bedDepth(0, centreBed), 0, centreBed], n: bowl.frame(.5, .999).n };
  } };
  emitSurface(mesh, seat, rim, linspace(0, 1, 10), { zone: ZONE.MACHINED, ao: .60, flip: true });

  function bolt(center, r, yaw, recessed) {
    const profile = [{ r: 0, a: -.005 }, { r, a: -.005, sharp: true }, { r, a: 0 }, { r: .92 * r, a: .0009, sharp: true }];
    if (recessed) profile.push({ r: .70 * r, a: .0009, sharp: true }, { r: .65 * r, a: -.0022, zone: ZONE.METAL },
      { r: .49 * r, a: -.0022, sharp: true, zone: ZONE.METAL }, { r: .47 * r, a: -.0004, sharp: true });
    profile.push({ r: 0, a: recessed ? -.0004 : .0009 });
    emitRevolve(mesh, center, 's', profile, 24, { zone: ZONE.MACHINED, closedProfile: false, squishFn(p, n) {
      const s = p[0] - center[0], w = p[1] - center[1], c = Math.cos(yaw), sn = Math.sin(yaw);
      p[0] = center[0] + s * c - w * sn; p[1] = center[1] + s * sn + w * c;
      const ns = n[0], nw = n[1]; n[0] = c * ns - sn * nw; n[1] = sn * ns + c * nw;
    } });
  }
  for (const sign of [-1, 1]) bolt([2.4785, sign * .0352, .3976], .00745, -sign * .57, false);
  const centreBolt = [2.488, 0, .3645];
  const gasket = [[.0070, -.005], [.0094, -.005], [.0094, -.0004], [.0089, .0002], [.0070, .0002]];
  emitRevolve(mesh, centreBolt, 's', gasket.map(([r, a]) => ({ r, a, sharp: true })), 32, { zone: ZONE.TRIM });
  bolt(centreBolt, .0075, 0, true);

  addCarrierLid(mesh);

  // The red strap appears edge-on in 009. Both quarter views see through
  // the loop. Its two ends disappear through the underside of the keel.
  const loop = pathThrough([[2.438, 0, .336], [2.441, 0, .324], [2.438, 0, .306],
    [2.434, 0, .296], [2.422, 0, .292], [2.405, 0, .292], [2.393, 0, .295],
    [2.389, 0, .303], [2.389, 0, .310], [2.394, 0, .318], [2.407, 0, .326]]);
  const flat = x => Math.sign(x) * Math.abs(x) ** .50;
  emitSweep(mesh, linspace(0, 1, 33).map(loop), (_, p) => [.0042 * flat(Math.cos(p)), .0025 * flat(Math.sin(p))],
    { zone: ZONE.TOWSTRAP, mirror: false, nSect: 16, refUp: [0, 1, 0] });
}

function addCarrierLid(mesh) {
  const lid = (t, v) => {
    const w = v * lerp(.048, .0635, t);
    const s = lerp(2.188 + .001 * v ** 6, 2.4978 - .003 * v ** 6, t);
    return [s, w, lerp(.4476, .4402, t) - .0007 * v ** 4];
  };
  const rows = linspace(0, 1, 11).map(v => {
    const point = (t, ds, dh) => vAdd(lid(t, v), [ds, 0, dh]);
    const edge = (t, sign) => linspace(0, Math.PI / 2, 5).map(q =>
      point(t, (t ? 1 : -1) * .0016 * Math.cos(q), sign * .0014 * Math.sin(q)));
    const side = sign => [...edge(1, sign), ...linspace(1, 0, 6).slice(1, -1).map(t =>
      point(t, 0, sign * .0014)), ...edge(0, sign).reverse()];
    return [...side(1), ...side(-1).reverse().slice(1)];
  });
  loft(mesh, rows, { centre: true });
  const cheek = analyticSurface((t, v) => {
    const [s, w, h] = lid(t, .98);
    return [s, w, h + v * (.0125 * (1 - clamp(t, 0, 1)) ** 1.3 + .0009)];
  });
  emitThickSurface(mesh, cheek, linspace(0, 1, 12), linspace(0, 1, 3), .0022, { zone: ZONE.CARBON });
  emitSweep(mesh, [[2.189, .0457, .4400], [2.190, .0460, .4605]],
    (_, a) => [.0010 * Math.cos(a), .0012 * Math.sin(a)], { zone: ZONE.MACHINED, nSect: 14 });

  // The horizontal dark window in 009 is interpreted as a wet safety
  // optic. The holder backs the lens and leaves its rear face exposed.
  const bar = (halfWidth, station, height, depth, zone, exponent) => {
    const stations = linspace(-1, 1, 11).map(v => [
      station - .0013 * v ** 6, halfWidth * v, RAIN_LENS.h - .00055 * v ** 4,
    ]);
    const profile = x => Math.sign(x) * Math.abs(x) ** exponent;
    emitSweep(mesh, stations, (_, a) => [height * profile(Math.cos(a)), depth * profile(Math.sin(a))],
      { mirror: false, zone, nSect: 24 });
  };
  bar(.062, 2.4660, .0049, .0230, ZONE.TRIM, .36);
  bar(.057, RAIN_LENS.s - .0024, .00215, .0024, ZONE.RAINLIGHT, .80);
}

// The backs of the panels around the rear outlet. The painted hems are
// already part of the two exterior panels. Start the return under their
// folded edges and follow each panel's own net towards the wheel, sharing
// the clam/fender seam all the way to the end of the air outlet.
const sillHeight = (s, w) => .3944 + .208 * (w - .905) + .063 * (2.1056 + .024 * (.905 - w) - s);
function returnSkin(name) {
  const panel = panelSurface(name), fender = name === 'fenderR';
  const hem = new Map(), seam = new Map(), arch = new Map();
  for (const { outer } of panelFaces(name)) {
    outer.forEach(([u, v, style], i) => {
      if (fender && style === 6 && panel.frame(u, v).p[0] > 1.78) arch.set(v, u);
      if (style !== 5 && style !== 0) return;
      if (panel.frame(u, v).p[0] < 2.09) return;
      const [x, y] = outer[(i + 1) % outer.length];
      if (style === 5) { hem.set(v, u); hem.set(y, x); }
      else { seam.set(u, v); seam.set(x, y); }
    });
  }
  const sorted = map => [...map].sort((a, b) => a[0] - b[0]);
  const edge = sorted(hem), joint = sorted(seam), trail = pchipPts(edge), corner = pchipPts(joint);
  const start = edge[0][0], end = edge.at(-1)[0], common = fender ? start : end;
  const archCut = fender ? pchipPts(sorted(arch)) : null;
  const front = joint.find(([u, v]) => panel.frame(u, v).p[0] > 2.108)[0];
  const samples = [start];
  for (let i = 1; i < edge.length; i++) {
    const a = edge[i - 1][0], b = edge[i][0];
    const divisions = Math.ceil((b - a) / (fender ? .008 : .011));
    for (let j = 1; j <= divisions; j++) samples.push(lerp(a, b, j / divisions));
  }
  const point = (v, t) => {
    const y = clamp(v, start, end), q = clamp(t, 0, 1);
    const along = fender ? 1 - sstep5(common, .38, y) : sstep5(.69, common, y);
    const archU = fender ? archCut.eval(Math.max(y, .36)) : 0;
    const to = fender ? lerp(archU, front, 1 - sstep5(common, .45, y)) : front;
    const u = lerp(trail.eval(y), to, q);
    const width = y + along * (corner.eval(lerp(trail.eval(common), front, q)) - common);
    const { p, n, su, sv } = panel.frame(u, width);
    const sill = fender ? sstep5(.31, .72, y) : 0;
    const wall = .00325 + .0007 * sstep5(0, .04, q)
      + lerp(.0018, .0086, sill) * sstep5(0, .89, q);
    const inside = vSub(p, vScale(n, wall));
    if (!fender) return inside;
    // Seat the tray on the inboard part of the sill and carry the other
    // end of the liner up to the rolled rear wheel cut.
    const seat = sstep5(.70, .80, y) * (1 - sstep5(.915, .958, inside[1]));
    inside[2] = lerp(inside[2], sillHeight(inside[0], inside[1]), seat * sstep5(.01, .062, q));
    if (y <= .40 || q <= .93) return inside;
    const rim = vNorm(vCross(n, vAdd(sv, vScale(su, archCut.deriv(y)))));
    const join = vAdd(vSub(p, vScale(n, .0075)), vScale(rim, .0039));
    return vLerp(inside, join, sstep5(.40, .54, y) * sstep5(.93, 1, q));
  };
  return { surface: analyticSurface(point), samples, common };
}

function addTailShell(mesh) {
  const upper = returnSkin('clam'), side = returnSkin('fenderR');
  // The small-radius roll at the wheel cut dies before the shoulder.
  // Keep the landing at q = .007 and the same course on the common seam.
  const hem = [.007, .016, .024, .035];
  const joint = [...hem, ...linspace(.05, 1, 7)];
  const section = (skin, v) => {
    if (skin === upper || v === side.common) return joint;
    const { p } = skin.surface.frame(v, .05), { p: end } = skin.surface.frame(v, 1);
    const steps = Math.max(6, Math.ceil(Math.hypot(...vSub(end, p)) / .018));
    if (v <= .40) return [...hem, ...linspace(.05, 1, steps + 1)];
    return [...hem, ...linspace(.05, .93, steps), .945, .960, .973, .984, .993, 1];
  };
  for (const skin of [upper, side]) {
    const frame = (v, q) => {
      const f = skin.surface.frame(v, q);
      if (v !== skin.common) return f;
      const other = skin === upper ? side : upper, g = other.surface.frame(other.common, q);
      return { p: vLerp(f.p, g.p, .5), n: vNorm(vAdd(f.n, g.n)) };
    };
    emitRows(mesh, { frame }, skin.samples, v => section(skin, v), {
      flip: true, zone: skin === side ? ZONE.PAINT : ZONE.CARBON,
    });
  }
  addSill(mesh);
}

// Thin carbon continuation of the painted corner. The cut between paint
// and carbon leads forward and outboard to the tyre. The free trailing
// edge falls towards the diffuser and has a rolled 1.8 mm return.
function addSill(mesh) {
  const r = .0009;
  const rows = linspace(.693, .905, 14).map(w => {
    const fall = .905 - w, s = 2.1056 + .024 * fall;
    const root = 1.9830 + .019 * fall;
    const point = (t, ds, dz) => {
      const x = lerp(s, root, t), y = w + .009 * t;
      return [x + ds, y, sillHeight(x, y) + dz];
    };
    const edge = (t, sign) => linspace(0, Math.PI / 2, 5).map(g => point(t,
      (t ? -r : r) * Math.cos(g), sign * r * Math.sin(g)));
    const side = sign => [...edge(0, sign), ...linspace(0, 1, 6).slice(1, -1).map(q => point(q, 0, sign * r)),
      ...edge(1, sign).reverse()];
    return [...side(1), ...side(-1).reverse().slice(1)];
  });
  loft(mesh, rows);

  // Bond the underside to the short flange at the inner edge of the
  // painted sill. The gap grows towards the forward end of the tray.
  const fender = panelSurface('fenderR');
  const roots = panelFaces('fenderR').flatMap(({ outer }) => outer.filter(p => p[2] === 18)).map(([u, v]) => {
    const { p, n, su } = fender.frame(u, v), out = vNorm(vCross(n, su));
    return vAdd(vSub(p, vScale(n, .0020)), vScale(out, .0018));
  });
  const base = pathThrough(roots);
  const web = analyticSurface((q, t) => {
    const [s, w, h] = base(q);
    return [s, w + .0020 * t, lerp(h, sillHeight(s, w + .0020), t)];
  });
  emitSurface(mesh, web, linspace(0, 1, 14), [0, .5, 1], { zone: ZONE.CARBON });

}

// The hot-air channel ends in a 180° hem. The first row has the same
// stations and normals as the deck. Roll each point in its own section
// plane, then follow the actual channel back underneath the cover.
function addTailLip(mesh) {
  const width = deckCourses, arc = linspace(0, Math.PI, 11);
  const ss = linspace(1.76, GH_S1, 25).slice(-7).reverse();
  const r = .00135, X = [1, 0, 0];
  const top = (s, q) => {
    const w = greenhouseEdge(s).w * q;
    const { h, n } = ghEvalAtSW(s, w);
    return { p: [s, w, h], n };
  };
  const rows = width.map(q => {
    const { p, n } = top(GH_S1, q), centre = vSub(p, vScale(n, r));
    const out = vNorm(vSub(X, vScale(n, n[0])));
    const round = arc.map(a => {
      const normal = vAdd(vScale(n, Math.cos(a)), vScale(out, Math.sin(a)));
      return { p: vAdd(centre, vScale(normal, r)), n: normal };
    });
    const underside = ss.slice(1).map(s => {
      const { p, n } = top(s, q);
      const depth = 2 * r + .0035 * sstep5(0, .075, GH_S1 - s);
      return { p: vSub(p, vScale(n, depth)), n: vScale(n, -1) };
    });
    return [...round, ...underside];
  });
  const indices = v => v.map((_, i) => i);
  emitSurface(mesh, { frame: (i, j) => rows[j][i] }, indices(rows[0]), indices(rows), { zone: ZONE.CARBON });

  const start = mesh.vertexCount, first = mesh.i.length;
  const side = (p, n) => mesh.v(p, vCross(n, X), ZONE.CARBON);
  const outer = rows.at(-1), tip = arc.map((_, i) => side(outer[i].p, outer[0].n));
  for (let i = 1; i < tip.length - 1; i++) mesh.tri(tip[0], tip[i], tip[i + 1]);
  let high = tip[0], low = tip.at(-1);
  for (let i = 1; i < ss.length; i++) {
    const { p, n } = top(ss[i], 1);
    const a = side(p, n), b = side(outer[arc.length - 1 + i].p, n);
    mesh.quad(high, low, b, a);
    high = a; low = b;
  }
  mesh.mirrorRange(start, first);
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
    loft(mesh, [[h0, .94], [h0 + e, 1], [h0 + l / 2, 1], [h1 - e, 1], [h1, .94]].map(([h, k]) => {
      const ring = linspace(0, 2 * Math.PI, 21).map(g => [c[0] + D * k * sq(Math.cos(g)), c[1] + W * k * sq(Math.sin(g)), h]);
      ring[ring.length - 1] = ring[0];
      return ring;
    }), { zone, mirror: false, convex: true });
  };
  const eye = (w, h) => emitRevolve(mesh, [S + .0012, w, h], 's', [{ r: .0014, a: -.0030 }, { r: .0040, a: -.0030, sharp: true }, { r: .0043, a: -.0025 },
    { r: .0043, a: .0016 }, { r: .0039, a: .0022, sharp: true }, { r: .0020, a: .0022, sharp: true }, { r: .0014, a: .0016, sharp: true }], 28, { zone: ZONE.METAL });
  // cylinder, collar, cap and the tapered pin on it
  turned([S - .0060, -.1300, .4370], [S - .0060, -.1300, .5150], [[0, .0030], [.006, .0039], [.5, .0039], [.994, .0039], [1, .0030]], ZONE.METAL, 24);
  turned([S - .0040, -.1311, .5150], [S - .0040, -.1311, .5349], [[0, .0050], [.02, .0062], [.5, .0062], [.55, .0066], [.98, .0066], [1, .0056]], ZONE.METAL, 28);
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
  mesh.label('floor');
  addFloor(mesh);
  mesh.label('diffuserFin');
  addDiffuserFin(mesh);
  mesh.label('plateColumn');
  addPlateColumn(mesh);
  mesh.label('rearFixture');
  addRearFixture(mesh);
  mesh.label('bayActuator');
  addBayActuator(mesh);
  mesh.label('tailShell');
  addTailShell(mesh);
  mesh.label('tailLip');
  addTailLip(mesh);
  mesh.label('tailWing');
  addTailWing(mesh);
  mesh.label('outboardLamps');
  addOutboardLamps(mesh);
}

export { addRear, RAIN_LENS };
