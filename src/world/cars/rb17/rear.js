// Floor, central rear fixture, wraparound wing and light signatures.
import { ZONE } from '../../carslot.js';
import { PKG } from './package.js';
import { addFloor } from './floor.js';
import { deckHeight, deckWidth, tailExitSide } from './sidepod.js';
import { analyticSurface, clamp, cubicPts, emitRevolve, emitSurface, emitSweep, emitThickSurface, emitWing, lerp, linspace, sstep5, vNorm } from './cad.js';

// Rear-facing surface of the dark window under the centre carrier's rolled lip.
const RAIN_LENS = { s: 2.3802, h: .4474 };

function pathThrough(points) {
  const t = [0];
  for (let i = 1; i < points.length; i++) t.push(t[i - 1] + Math.hypot(...points[i].map((x, j) => x - points[i - 1][j])));
  const last = t.at(-1);
  const curves = points[0].map((_, j) => cubicPts(points.map((p, i) => [t[i] / last, p[j]])));
  return u => curves.map(curve => curve.eval(clamp(u, 0, 1)));
}

function addTailWing(mesh) {
  // Separate leading and trailing rails of the return. In side view 004
  // both sweep towards the wheel as they descend. In plan 005 the leading
  // rail wraps around the OUTSIDE of the rear shoulder. 009 supplies the
  // height and width around the corner and across the lower light shelf.
  const section = pathThrough([
    [2.115, 0.000, 0.726, 2.428, 0.000, 0.819],
    [2.115, 0.122, 0.720, 2.427, 0.120, 0.814],
    [2.116, 0.242, 0.702, 2.425, 0.240, 0.797],
    [2.119, 0.473, 0.697, 2.416, 0.475, 0.790],
    [2.119, 0.740, 0.693, 2.392, 0.740, 0.785],
    [2.115, 0.851, 0.688, 2.385, 0.850, 0.778],
    [2.089, 0.932, 0.684, 2.405, 0.927, 0.755],
    [2.064, 0.972, 0.679, 2.414, 0.965, 0.719],
    [2.043, 1.000, 0.650, 2.399, 0.990, 0.657],
    [2.025, 1.016, 0.565, 2.374, 1.002, 0.555],
    [2.012, 1.021, 0.477, 2.348, 1.003, 0.470],
    [2.010, 1.014, 0.411, 2.332, 0.988, 0.413],
    [2.080, 0.983, 0.389, 2.313, 0.966, 0.407],
    [2.146, 0.878, 0.365, 2.294, 0.871, 0.389],
    [2.168, 0.706, 0.334, 2.271, 0.677, 0.352],
  ]);
  const wing = linspace(0, 1, 126).map(t => {
    const station = section(t), rolling = sstep5(0.57, 0.86, t);
    const p = section(t - 0.001), q = section(t + 0.001);
    const roll = sstep5(0, .122, station[1]);
    const up = vNorm([0, roll * (p[2] + p[5] - q[2] - q[5]), q[1] + q[4] - p[1] - p[4]]);
    return { le: station.slice(0, 3), te: station.slice(3), up,
      thickness: lerp(0.027, 0.014, rolling), camber: 0.004, teThick: 0.003 };
  });
  // The central chord carries the active flap. The curved returns remain fixed.
  const nFlap = wing.findIndex(p => p.le[1] > 0.858);
  const main = wing.slice(0, nFlap + 1).map(p => ({
    ...p, te: p.le.map((x, i) => lerp(x, p.te[i], i === 2 ? 0.60 : 0.65)), teThick: 0.004,
  }));
  const flap = wing.slice(0, nFlap + 1).map((p, i) => ({
    ...p, le: [main[i].te[0] + 0.0035, main[i].te[1], main[i].te[2] + 0.0025],
    thickness: 0.012, camber: 0.002,
  }));
  emitWing(mesh, main, { nChord: 32, zone: ZONE.CARBON, capStart: false });
  emitWing(mesh, flap, { nChord: 24, zone: ZONE.CARBON, part: PKG.PART.REAR_FLAP, capStart: false });
  // In 004 the exterior endplate continues past the lamp without a
  // horizontal break. The lamp shelf branches from its *inside* in 006.
  const split = wing.findIndex(p => p.le[2] < .414);
  const corner = wing[split];
  const endplate = linspace(0, 1, 34).slice(1).map(t => {
    const roll = t ** 7;
    return {
      le: [lerp(corner.le[0], 1.932, t) + .015 * roll, lerp(corner.le[1], .963, t),
        lerp(corner.le[2], .082, t) + .010 * roll],
      te: [lerp(corner.te[0], 2.221, t) - .006 * roll, lerp(corner.te[1], .951, t),
        lerp(corner.te[2], .082, t) + .010 * roll],
      up: vNorm([0, 1, lerp(corner.up[2], -.12, sstep5(0,.16,t))]),
      thickness: lerp(corner.thickness,.008,t), camber: lerp(corner.camber,.002,t), teThick: .003,
    };
  });
  emitWing(mesh, [...wing.slice(nFlap, split + 1), ...endplate], { nChord: 36, zone: ZONE.CARBON });
  const shelf = wing.slice(split).map((p, i) => {
    const seat = .0045 * (1 - sstep5(0, 4, i));
    return { ...p, le: [p.le[0], p.le[1] - seat, p.le[2]], te: [p.te[0], p.te[1] - seat, p.te[2]] };
  });
  emitWing(mesh, shelf, { nChord: 25, zone: ZONE.CARBON });
  addOutboardLamps(mesh);

  // Two supports sit inside the bays in 007/008; their feet track the clam.
  for (const w of [0.14, 0.82]) {
    const foil = main.reduce((a, b) => Math.abs(a.le[1] - w) < Math.abs(b.le[1] - w) ? a : b);
    const pylon = analyticSurface((t, phi) => {
      const q = (1 - Math.cos(phi)) / 2;
      const foot = 2.036 + 0.103 * q, head = 2.156 + 0.097 * q;
      const s = lerp(foot, head, t), y = w + 0.010 * Math.sin(Math.PI * t)
        + lerp(0.0064, 0.0039, t) * Math.sin(phi) * (1.30 - 0.64 * q);
      const chord = (head - foil.le[0]) / (foil.te[0] - foil.le[0]);
      const ceiling = lerp(foil.le[2], foil.te[2], chord) - 0.007 * Math.sin(Math.PI * chord);
      return [s, y, lerp(deckHeight(foot, y) - 0.0008, ceiling, t)];
    });
    emitSurface(mesh, pylon, linspace(0, 1, 22), linspace(0, 2 * Math.PI, 40), { zone: ZONE.CARBON });
  }
}

function addOutboardLamps(mesh) {
  // In 006 and 007 the strip ends inside a black ferrule, with a short
  // light-coloured pin at the diffuser. 008 sees the top of the shelf.
  // Both opposite quarters put the inner end forward of the outer one.
  const rail = w => {
    const t = (w - .685) / (.962 - .685);
    return [2.270 + .0375 * t - .0015 * t * t, w, .3466 + .0534 * t];
  };
  const sweep = (a, b, depth, height, ds, dh, zone) => {
    const path = linspace(a, b, Math.max(2, Math.ceil((b - a) / .008))).map(w => {
      const [s, , h] = rail(w);
      return [s + ds, w, h + dh];
    });
    emitSweep(mesh, path, (_, phi) => [height * Math.cos(phi), depth * Math.sin(phi)],
      { zone, nSect: 20 });
  };
  // The lens projects from a shallow black extrusion. Its upper side keys
  // into the underside of the fixed wing return along the whole span.
  sweep(.678, .970, .0068, .0060, -.0058, .0024, ZONE.TRIM);
  sweep(.685, .962, .0033, .0038, 0, 0, ZONE.TAILLIGHT);
  for (const [a, b] of [[.678, .6852], [.9618, .9695]]) {
    sweep(a, b, .0056, .0058, -.0009, 0, ZONE.TRIM);
  }
  sweep(.665, .6783, .0041, .0038, -.0012, -.0003, ZONE.MACHINED);
  const pin = rail(.6665);
  emitSweep(mesh, [[2.2725, .650, .332], [2.271, .654, .336], [2.268, .6585, .339],
    [pin[0] - .0012, pin[1], pin[2] - .0003]],
    (_, a) => [.0044 * Math.cos(a), .0046 * Math.sin(a)], { zone: ZONE.TRIM, nSect: 16 });
  sweep(.9692, .988, .0042, .0041, -.0018, -.0004, ZONE.CARBON);
}

// Thin vertical fin beneath the tunnel roof, visible edge-on in 009.
function addDiffuserFin(mesh) {
  const bottom = pathThrough([[1.57, .098], [1.635, .098], [1.737, .097], [1.830, .101],
    [1.927, .109], [1.966, .113], [1.974, .117]]);
  const top = pathThrough([[1.57, .113], [1.67, .125], [1.78, .146], [1.87, .171],
    [1.947, .203], [2.011, .240]]);
  const fin = analyticSurface((u, v) => {
    const lo = bottom(u), hi = top(u), t = clamp(v, 0, 1);
    return [lerp(lo[0], hi[0], t), 0, lerp(lo[1], hi[1], t)];
  });
  emitThickSurface(mesh, fin, linspace(0, 1, 47), linspace(0, 1, 9), .0045,
    { mirror: false, zone: ZONE.CARBON });
}

function addRearFixture(mesh) {
  // The recessed metal plate has a rectangular brow and a rounded shield-
  // shaped underside. The back of the pocket is 28 mm ahead of its rim.
  const perimeter = pathThrough([[0, .443], [.026, .443], [.048, .443], [.056, .4426],
    [.0602, .4408], [.0620, .4373], [.0623, .432], [.062, .418], [.0611, .411],
    [.0577, .404], [.050, .395], [.036, .382], [.023, .372], [.011, .3653], [0, .3633]]);
  // 004 resolves the forward slope of the lower lip in profile. 009
  // resolves the height and width of the shield. The cap clears the plate.
  const faceS = h => 2.359 + .225 * (h - .3633);
  const seats = [
    [.0365, .4094, .0072, faceS(.4094) - .0273, -.58],
    [0, .3784, .0078, faceS(.3784) - .0175, 0],
  ];
  const section = pathThrough([
    // recess depth, transverse and vertical scale about the centre
    [-.030, .95, .95], [-.017, 1, 1], [-.006, 1, 1], [-.002, .99, .992],
    [0, .963, .963], [.0004, .91, .905], [-.001, .855, .837], [-.005, .829, .801],
    [-.014, .797, .747], [-.023, .728, .670], [-.027, .615, .564],
    [-.028, .44, .395], [-.0282, .23, .202], [-.0282, 0, 0],
  ]);
  const dish = analyticSurface((u, v) => {
    const [w, h] = perimeter(u), [ds, sw, sh] = section(v);
    const height = .406 + (h - .406) * sh;
    const width = w * sw;
    let s = faceS(height) + ds;
    // Each circular insert has a flat seat in the curved bowl.
    if (v > .115) for (const [bw, bh, r, station, yaw] of seats) {
      const offset = width - bw, radius = Math.hypot(offset / Math.cos(yaw), height - bh);
      const weight = sstep5(.115, .180, v) * (1 - sstep5(r + .0006, r + .012, radius));
      s = lerp(s, station - Math.tan(yaw) * offset, weight);
    }
    return [s, width, height];
  });
  const rim = linspace(0, 1, 63);
  const finish = (_u, v, p) => v < .10 && p[0] < faceS(p[2]) - .006 ? ZONE.CARBON : ZONE.MACHINED;
  emitSurface(mesh, dish, rim, linspace(0, 1, 70), { zone: finish, ao: .90, flip: true });

  // 006 looks along a top edge from the two forward corners to the rim.
  // 007 sees the other side and the gap above. The blue paddock car shows
  // a narrow carbon casing here. Its hidden foot seats on the tunnel roof.
  const housing = pathThrough([
    // station, half width, bottom and top of each transverse section
    [2.161, .042, .303, .440], [2.173, .046, .305, .447],
    [2.179, .0475, .308, .448], [2.208, .049, .316, .448],
    [2.259, .053, .327, .449], [2.296, .056, .335, .450],
    [2.318, .0575, .343, .449], [faceS(.406) - .030, .0623 * .95, .365435, .44115],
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
    return [s, w, h + v * (.017 * (1 - clamp(t, 0, 1)) ** 1.3 + .0009)];
  });
  emitThickSurface(mesh, cheek, linspace(0, 1, 28), linspace(0, 1, 5), .0022, { zone: ZONE.CARBON });
  emitSweep(mesh, [[2.1759, .0447, .4460], [2.1773, .0456, .4652]],
    (_, a) => [.0010 * Math.cos(a), .0012 * Math.sin(a)], { zone: ZONE.MACHINED, nSect: 14 });

  // 009 and the dry Goodwood car show a dark horizontal face below the
  // lip. Its use as the wet safety optic is inferred from that housing.
  const bar = (halfWidth, offset, height, depth, zone, exponent) => {
    const stations = linspace(-1, 1, 43).map(v => [
      RAIN_LENS.s + offset - .002 * v ** 6, halfWidth * v, RAIN_LENS.h - .00055 * v ** 4,
    ]);
    const profile = x => Math.sign(x) * Math.abs(x) ** exponent;
    emitSweep(mesh, stations, (_, a) => [height * profile(Math.cos(a)), depth * profile(Math.sin(a))],
      { mirror: false, zone, nSect: 20 });
  };
  bar(.0603, -.0162, .0046, .0148, ZONE.TRIM, .45);
  bar(.0560, -.0022, .0024, .0022, ZONE.RAINLIGHT, .80);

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
    bolt([station + .0007, w, h], r, yaw, w === 0);
    if (w) bolt([station + .0007, -w, h], r, -yaw, false);
  }

  // The red loop is edge-on in 009. Both quarter photographs see through it.
  const loop = pathThrough([[2.304, 0, .350], [2.288, 0, .347], [2.283, 0, .341], [2.282, 0, .329],
    [2.285, 0, .318], [2.294, 0, .312], [2.312, 0, .312], [2.319, 0, .317],
    [2.325, 0, .344], [2.325, 0, .354], [2.314, 0, .356], [2.304, 0, .350]]);
  const flat = x => Math.sign(x) * Math.abs(x) ** .50;
  emitSweep(mesh, linspace(0, 1, 64).map(loop), (_, p) => [.0041 * flat(Math.cos(p)), .0018 * flat(Math.sin(p))],
    { zone: ZONE.TOWSTRAP, mirror: false, nSect: 16, refUp: [0, 1, 0], capStart: false, capEnd: false });
}

// The painted trailing edge folds over the rear wheel exits. It runs above
// the carbon diffuser and is seen through the open wing returns in 009.
function addTrailingEdge(mesh) {
  const s = 2.19, wi = 0.141, wo = deckWidth(s);
  const foot = tailExitSide(1);
  const sill = pathThrough([[foot[1], foot[2]], [0.9365, 0.4222], [0.9196, 0.4154],
    [0.8729, 0.4059], [0.8035, 0.3930], [0.7318, 0.3795], [0.6649, 0.3650]]);
  const rim = u => {
    if (u <= 1) {
      const w = lerp(wi, wo, clamp(u, 0, 1));
      return [s, w, deckHeight(s, w)];
    }
    if (u <= 2) return tailExitSide(u - 1);
    const v = clamp(u - 2, 0, 1), [w, h] = sill(v);
    return [s - 0.020 * v * v, w, h];
  };
  const strip = analyticSurface((u, v) => {
    const p = rim(u), a = rim(u - 0.0005), b = rim(u + 0.0005);
    const outer = vNorm([0, a[2] - b[2], b[1] - a[1]]);
    const r = lerp(0.0018, 0.0026, sstep5(0.60, 1.6, u));
    const angle = Math.PI * clamp(v, 0, 1);
    const n = r * (Math.cos(angle) - 1);
    return [p[0] + r * Math.sin(angle), p[1] + n * outer[1], p[2] + n * outer[2]];
  });
  const widths = [...linspace(0, 1, 105), ...linspace(1, 2, 31).slice(1), ...linspace(2, 3, 49).slice(1)];
  emitSurface(mesh, strip, widths, linspace(0, 1, 13), { flip: true, zone: ZONE.PAINT });
  const under = analyticSurface((u, v) => {
    const p = strip.frame(u, 1).p, t = clamp(v, 0, 1);
    const chord = lerp(0.089, 0.167, sstep5(1.15, 2.56, u));
    const rise = lerp(0.012, -0.017, sstep5(0.95, 2.0, u));
    return [p[0] - chord * t, p[1] - 0.003 * sstep5(0.87, 1.22, u) * t, p[2] + rise * t];
  });
  emitSurface(mesh, under, widths, linspace(0, 1, 12), { flip: true, zone: ZONE.CARBON, ao: 0.63 });
  const centre = analyticSurface((w, t) => {
    const y = clamp(w / wi, 0, 1);
    const h = lerp(0.5194 + 0.040 * y ** 2, deckHeight(s, wi), y ** 3);
    return [s - 0.088 * t, w, h + 0.019 * Math.sin(Math.PI * t / 2)];
  });
  emitThickSurface(mesh, centre, linspace(0, wi, 26), linspace(0, 1, 12), 0.0045,
    { zone: ZONE.CARBON, capU0: false });
}

function addRear(mesh) {
  addFloor(mesh);
  addDiffuserFin(mesh);
  addRearFixture(mesh);
  addTrailingEdge(mesh);
  addTailWing(mesh);
}

export { addRear, RAIN_LENS };
