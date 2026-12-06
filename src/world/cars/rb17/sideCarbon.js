// Carbon beside the sill: the vane behind the front wheel with its shelf, the fence ahead of the rear wheel, the floor
// stay and the fixings of the undercut. Edges triangulated from photographs 003, 004, 006 and 007.
import { ZONE } from '../../carslot.js';
import { analyticSurface, clamp, emitSurface, emitSweep, emitThickSurface, lerp, linspace, pchipPts, sstep5, vAdd, vLerp, vScale, vSub, vNorm, vCross } from './cad.js';

import { MOUTH_LIP } from './panelData.js';

const column = (rows, k) => pchipPts(rows.map((r) => [r[0], r[k]]));

// ---- vane --------------------------------------------------------------------------------------------------------
// Trailing edge, from the floor up to the lip of the mouth: h, s, w.
const VANE_EDGE = [[.0705, -.306, 1.006], [.074, -.2965, 1.014], [.082, -.2905, 1.020], [.095, -.2865, 1.0225], [.111, -.2850, 1.0215], [.149, -.2860, 1.0105],
  [.196, -.299, .9895], [.258, -.337, .9655], [.305, -.3775, .945], [.357, -.432, .9225], [.4025, -.485, .9025],
  [.449, -.539, .884], [.505, -.607, .8665], [.5414, -.6524, .8562], [.5583, -.6735, .8523], [.5727, -.6905, .8507], [.5803, -.6995, .8500],
  [.5865, -.7050, .8497], [.592, -.7078, .8496], [.598, -.7085, .8497], [.605, -.7078, .8502], [.612, -.7050, .8512], [.618, -.7015, .8530]];
const LEAD_S = -1.045;
const rail = (pts) => [0, 1, 2].map((k) => pchipPts(pts.map((p, i) => [i / (pts.length - 1), p[k]])));
let _vane = null;
const vaneCurves = () => _vane ??= {
  edgeS: column(VANE_EDGE, 1), edgeW: column(VANE_EDGE, 2),
  leadW: pchipPts([[.07, .640], [.124, .6335], [.198, .6268], [.31, .6244], [.42, .6262], [.494, .6317], [.568, .6427], [.588, .6465], [.617, .657]]),
  rimAt: rail(shelfRim), noseAt: rail(shelfNose),
};
// One plate, narrow and nearly upright, bowed outboard below the shelf so that its tail lies along the car.
function vanePoint(u, h) {
  const { edgeS, edgeW, leadW } = vaneCurves();
  const se = edgeS.eval(h), we = edgeW.eval(h), bow = .006 + .034 * sstep5(.53, .37, h);
  return [lerp(LEAD_S, se, u), lerp(leadW.eval(h), we, u) + bow * Math.sin(Math.PI * clamp(u, 0, 1) ** 1.15), h];
}

// Shelf: the rim of the mouth runs on as the edge of a thin blade that dies into the vane.
const shelfRim = [[-.960, .9690, .2993], [-.952, .9655, .2991], [-.944, .9621, .2994], [-.930, .9560, .2996], [-.880, .9345, .3010], [-.825, .9090, .3030], [-.780, .8890, .3048],
  [-.735, .8680, .3064], [-.690, .8560, .3078], [-.640, .8490, .3090]];
const shelfNose = [[-1.06, .930, .2945], [-1.055, .926, .2945], [-1.05, .920, .2945], [-1.04, .910, .2945], [-1.02, .890, .2945], [-1.00, .870, .2955], [-.95, .835, .2980],
  [-.89, .805, .3015], [-.80, .800, .3050], [-.640, .8480, .3085]];

function addVane(mesh) {
  const { edgeS, rimAt, noseAt } = vaneCurves();
  const plate = analyticSurface(vanePoint, 4e-4, 4e-4);
  emitThickSurface(mesh, plate, linspace(0, 1, 60), linspace(.0705, .617, 110), .0042, { zone: ZONE.CARBON, flip: true, ao: .82 });
  const edge = linspace(.0705, .617, 130).map((h) => vanePoint(1, h));
  emitSweep(mesh, edge, (_, phi) => [.0030 * Math.cos(phi), .0030 * Math.sin(phi)], { zone: ZONE.CARBON, nSect: 12 });
  const lead = linspace(.0705, .612, 60).map((h) => vanePoint(0, h));
  emitSweep(mesh, lead, (_, phi) => [.0024 * Math.cos(phi), .0024 * Math.sin(phi)], { zone: ZONE.CARBON, nSect: 10 });
  const shelf = analyticSurface((q, v) => {
    const a = rimAt.map((r) => r.eval(q)), b = noseAt.map((r) => r.eval(q)), p = vLerp(a, b, v);
    return [p[0], p[1], p[2] + .004 * Math.sin(Math.PI * v)];
  }, 4e-4, 4e-4);
  emitThickSurface(mesh, shelf, linspace(.21, 1, 60), linspace(0, 1, 16), .0040, { zone: ZONE.CARBON, ao: .75 });
  // a soft fillet where the blade runs up the vane's face
  const fillet = analyticSurface((s, t) => {
    const u = (s - LEAD_S) / (edgeS.eval(.31) - LEAD_S), h0 = .3035 + .006 * sstep5(-.92, -.64, s), r = .034 * (1 - .55 * sstep5(-.80, -.62, s)), a = t * Math.PI / 2;
    const foot = vanePoint(clamp(u, 0, 1), h0 + r);
    return [s, foot[1] + .0026 + r * (1 - Math.sin(a)), h0 + .002 + r * (1 - Math.cos(a))];
  }, 4e-4, 4e-4);
  emitSurface(mesh, fillet, linspace(-.93, -.628, 44), linspace(0, 1, 12), { zone: ZONE.CARBON, flip: true, ao: .7 });
  const rim = linspace(.21, 1, 70).map((q) => rimAt.map((r) => r.eval(q)));
  emitSweep(mesh, rim, (t, phi) => { const r = lerp(.0034, .0016, t); return [r * Math.cos(phi), r * Math.sin(phi)]; }, { zone: ZONE.CARBON, nSect: 10 });
}

// ---- rolled lip of the mouth ------------------------------------------------------------------------------------------
// The skins of the bonnet, the front fender and the pod all end on this one bead.
const LIP = MOUTH_LIP;
function addMouthLip(mesh) {
  const n = LIP.length, arc = [0];
  for (let i = 1; i < n; i++) arc.push(arc[i - 1] + Math.hypot(...vSub(LIP[i].slice(0, 3), LIP[i - 1].slice(0, 3))));
  const total = arc[n - 1], radius = (l) => {
    const aft = clamp((total - l) / .16, 0, 1), fore = clamp(l / .03, 0, 1);
    return (.0030 * Math.sqrt(aft * (2 - aft)) + .0006) * (.80 + .20 * fore);
  };
  // Rolled under from the skins: its crown lies in their surface where they stop, its outer side on the lip itself.
  const spine = LIP.map(([a, b, c, x, y, z, u, v, w], i) => { const r = radius(arc[i]); return [a - (x - u) * r, b - (y - v) * r, c - (z - w) * r]; });
  emitSweep(mesh, spine, (t, phi) => { const r = radius(t * total); return [r * Math.cos(phi), r * Math.sin(phi)]; }, { zone: ZONE.PAINT, nSect: 18 });
  // Behind the bead the skin returns into the opening as a narrow painted flange.
  const flange = analyticSurface((x, t) => {
    const f = clamp(x, 0, 1) * (n - 1), i = Math.min(n - 2, Math.floor(f)), k = f - i, at = (j) => lerp(LIP[i][j], LIP[i + 1][j], k);
    const l = lerp(arc[i], arc[i + 1], k), r = radius(l), reach = .0085 * sstep5(.07, .15, l) * sstep5(0, .12, total - l);
    const c = [0, 1, 2].map((j) => at(j) - at(j + 3) * r * 1.85 + at(j + 6) * r);
    return [0, 1, 2].map((j) => c[j] - at(j + 3) * (.0012 + .0022 * t) * t + at(j + 6) * reach * t);
  }, 3e-4, 3e-4);
  emitSurface(mesh, flange, linspace(0, 1, 160), linspace(0, 1, 5), { zone: ZONE.PAINT, ao: .8 });
}

// ---- fence ahead of the rear wheel ---------------------------------------------------------------------------------
function addFence(mesh) {
  const fenceTop = pchipPts([[.726, .0415], [.744, .051], [.785, .090], [.827, .129], [.869, .175], [.910, .221], [.952, .267], [.985, .3025],
    [1.006, .3225], [1.026, .3340], [1.050, .3405], [1.080, .3455], [1.130, .3520], [1.192, .3590]]);
  const fenceFoot = pchipPts([[.726, .0405], [.920, .0385], [.932, .052], [.946, .068], [.972, .098], [.996, .123], [1.016, .1355], [1.040, .1405],
    [1.135, .1420], [1.160, .1385], [1.174, .122], [1.182, .090], [1.1865, .0385], [1.192, .0365]]);
  const plate = analyticSurface((s, t) => [s, lerp(1.0220, 1.0305, sstep5(0, 1, t)) + .0015 * Math.sin(Math.PI * t), lerp(fenceFoot.eval(s), fenceTop.eval(s), t)], 3e-4, 4e-4);
  const s = [...linspace(.7275, .92, 60), ...linspace(.9215, 1.04, 70), ...linspace(1.042, 1.155, 30), ...linspace(1.156, 1.192, 60)];
  emitThickSurface(mesh, plate, s, linspace(0, 1, 18), .0042, { zone: ZONE.CARBON, flip: true, ao: .84 });
  const edge = [...linspace(.7275, 1.09, 110)].map((x) => [x, plate.frame(x, 1).p[1], fenceTop.eval(x)]);
  emitSweep(mesh, edge, (_, phi) => [.0025 * Math.cos(phi), .0025 * Math.sin(phi)], { zone: ZONE.CARBON, nSect: 8 });
  // foot flange bonded to the strip
  const foot = analyticSurface((x, t) => [x, 1.0235 + .010 * t, .0400 + .0065 * (1 - t) ** 2], 3e-4, 4e-4);
  emitSurface(mesh, foot, linspace(.722, .924, 30), linspace(0, 1, 6), { zone: ZONE.CARBON, ao: .8 });
}

// ---- stay, gussets and fixings -----------------------------------------------------------------------------------------
function addStay(mesh) {
  const top = [.4118, .9045, .2830], foot = [.5500, 1.0000, .0520];
  const rod = (a, b, r, n = 8) => emitSweep(mesh, linspace(0, 1, n).map((t) => vLerp(a, b, t)), (_, phi) => [r * Math.cos(phi), r * Math.sin(phi)], { zone: ZONE.METAL, nSect: 12 });
  rod(vLerp(top, foot, .04), vLerp(top, foot, .97), .0019);
  emitSweep(mesh, linspace(0, 1, 18).map((t) => vLerp(vLerp(top, foot, -.015), vLerp(top, foot, .135), t)),
    (t, phi) => { const r = .0062 * Math.sqrt(Math.max(.03, 1 - ((t - .34) / .66) ** 2 * (t > .34 ? .72 : 0) - ((.34 - t) / .34) ** 2 * (t < .34 ? .95 : 0))); return [r * Math.cos(phi), r * Math.sin(phi)]; },
    { zone: ZONE.CARBON, nSect: 14 });
  rod(vLerp(top, foot, .955), vLerp(top, foot, 1.01), .0042);
  for (const dw of [-.0062, .0062]) {
    const lug = analyticSurface((x, t) => [foot[0] - .010 + .020 * x, foot[1] + dw, .0455 + .0165 * t * (1 - .35 * (2 * x - 1) ** 2)], 1e-3, 1e-3);
    emitThickSurface(mesh, lug, linspace(0, 1, 8), linspace(0, 1, 5), .0026, { zone: ZONE.METAL });
  }
  for (const s of [.235, .568]) {
    const gusset = analyticSurface((x, t) => [s, lerp(.990, .962, x), lerp(.0475, .0675, Math.max(.02, x) * t)], 1e-3, 1e-3);
    emitThickSurface(mesh, gusset, linspace(0, 1, 8), linspace(0, 1, 5), .0028, { zone: ZONE.CARBON });
  }
  for (const [p, n] of [[[-.044, .7672, .151], [0, 1, .02]], [[.128, .8135, .1085], [-.05, .93, .36]], [[.292, .8200, .1045], [-.02, .92, .38]]]) {
    const z = vNorm(n), x = vNorm(vCross([1, 0, 0], z)), y = vCross(z, x);
    const cap = analyticSurface((a, r) => vAdd(vAdd(vAdd(p, vScale(z, .0014 * (1 - r * r) + .0004)), vScale(x, .0052 * r * Math.cos(a))), vScale(y, .0052 * r * Math.sin(a))), 1e-3, 1e-3);
    emitSurface(mesh, cap, linspace(0, 2 * Math.PI, 17), linspace(.02, 1, 5), { zone: ZONE.METAL, ao: .7, flip: true });
  }
}

// ---- unpainted roof behind the front-wheel mouth opening ---------------------------------------------------------------
function addLiners(mesh) {
  const roofLip = MOUTH_LIP.filter((p) => p[2] > 0.585 && p[0] < -0.652);
  const lipAt = [0, 1, 2].map((k) => pchipPts(roofLip.map((p, i) => [i / (roofLip.length - 1), p[k] - p[k + 3] * .0086 + p[k + 6] * .0105])));
  const innerW = pchipPts([[-1.02, .735], [-.96, .715], [-.86, .675], [-.76, .655], [-.65, .690]]);
  const innerH = pchipPts([[-1.02, .584], [-.90, .587], [-.76, .592], [-.65, .600]]);
  const roof = analyticSurface((u, v) => {
    const t = clamp(u, 0, 1), q = clamp(v, 0, 1), a = lipAt.map((c) => c.eval(t)), s = lerp(a[0], a[0] - .02 * (1 - t), q);
    const w = lerp(a[1], innerW.eval(a[0]), q), drop = sstep5(0, .75, q);
    return [s, w, lerp(a[2], innerH.eval(a[0]), drop) - .010 * sstep5(.90, 1, q) ** 2];
  }, 4e-4, 4e-4);
  emitThickSurface(mesh, roof, linspace(0, 1, 60), linspace(0, 1, 26), .0022, { zone: ZONE.CARBON, ao: .62 });
}

function addSideCarbon(mesh) {
  addVane(mesh);
  addMouthLip(mesh);
  addFence(mesh);
  addStay(mesh);
}

export { addSideCarbon, addLiners };
