// Floor, central rear fixture, wraparound wing and light signatures.
import { ZONE } from '../../carslot.js';
import { PKG } from './package.js';
import { addFloor } from './floor.js';
import { deckHeight, deckWidth, tailExitSide } from './sidepod.js';
import { analyticSurface, clamp, cubicPts, emitRevolve, emitSurface, emitSweep, emitThickSurface, emitWing, lerp, linspace, sstep5, vNorm } from './cad.js';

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
    [2.089, 0.982, 0.382, 2.330, 0.958, 0.388],
    [2.182, 0.884, 0.353, 2.344, 0.868, 0.372],
    [2.222, 0.685, 0.329, 2.364, 0.685, 0.348],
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
  emitWing(mesh, wing.slice(nFlap), { nChord: 36, zone: ZONE.CARBON });

  const blade = analyticSurface((u, v) => {
    const t = clamp(v, 0, 1), x = clamp(u, 0, 1);
    const w = lerp(lerp(1.014, 0.988, x), 0.963 - 0.012 * x, t) + 0.006 * Math.sin(Math.PI * x);
    const round = t ** 6;
    const s = lerp(lerp(2.009, 1.932, t) + 0.015 * round, lerp(2.332, 2.236, t) - 0.016 * round, x);
    const h = lerp(0.412 - 0.014 * x, 0.078 + 0.014 * (2 * x - 1) ** 6, t);
    return [s, w, h];
  });
  emitThickSurface(mesh, blade, linspace(0, 1, 30), linspace(0, 1, 30), 0.008, { zone: ZONE.CARBON });
  const addLight = (line, part, radius) => emitSweep(mesh, line,
    (_, phi) => [radius * Math.cos(phi), radius * Math.sin(phi)], { zone: ZONE.TAILLIGHT, part, nSect: 16 });
  const lowerRail = wing.filter(p => p.te[2] < 0.391 && p.te[1] <= 0.965);
  addLight(lowerRail.map(p => [p.te[0] + 0.0015, p.te[1], p.te[2]]), PKG.PART.BODY, 0.0045);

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
  const section = pathThrough([
    // aft station, transverse scale, vertical scale about the centre of the recess
    [2.416, .95, .95], [2.429, 1, 1], [2.440, 1, 1], [2.444, .99, .992],
    [2.446, .963, .963], [2.4464, .91, .905], [2.445, .855, .837], [2.441, .829, .801],
    [2.432, .797, .747], [2.423, .728, .670], [2.419, .615, .564],
    [2.418, .44, .395], [2.4178, .23, .202], [2.4178, 0, 0],
  ]);
  const dish = analyticSurface((u, v) => {
    const [w, h] = perimeter(u), [s, sw, sh] = section(v);
    return [s, w * sw, .406 + (h - .406) * sh];
  });
  const rim = linspace(0, 1, 63);
  emitSurface(mesh, dish, rim, linspace(0, 1, 49), { zone: ZONE.MACHINED, ao: .96, flip: true });
  const vs = mesh.vertexCount, ix = mesh.i.length, forward = [-1, 0, 0];
  const centre = mesh.v([section(0)[0], 0, .406], forward, ZONE.MACHINED, .75);
  const back = rim.map(u => mesh.v(dish.frame(u, 0).p, forward, ZONE.MACHINED, .75));
  for (let i = 1; i < back.length; i++) mesh.tri(centre, back[i - 1], back[i]);
  mesh.mirrorRange(vs, ix);
  const brow = linspace(-1, 1, 37).map(x => [2.433 - .003 * x ** 4, .060 * x, .450 - .0007 * x ** 4]);
  emitSweep(mesh, brow, (_, p) => [.0033 * Math.cos(p), .009 * Math.sin(p)],
    { mirror: false, zone: ZONE.CARBON, nSect: 20 });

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
  for (const side of [-1, 1]) bolt([2.4263, side * .0365, .4094], .0072, -side * .58, false);
  bolt([2.4395, 0, .3784], .0078, 0, true);

  // The red loop is edge-on in 009. Both quarter photographs see through it.
  const loop = pathThrough([[2.390, 0, .352], [2.375, 0, .349], [2.368, 0, .343], [2.366, 0, .329],
    [2.369, 0, .316], [2.379, 0, .310], [2.399, 0, .310], [2.408, 0, .315],
    [2.414, 0, .343], [2.413, 0, .351], [2.402, 0, .353], [2.390, 0, .352]]);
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

export { addRear };
