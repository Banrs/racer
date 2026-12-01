// Upper rear wing: two foils that turn down into paired side blades, a beam under them, and four supports.
// Car frame [s aft, w right, h up]. Every rail below is triangulated from three or more studio photographs.
import { ZONE } from '../../carslot.js';
import { PKG, greenhouseEdge } from './package.js';
import { panelHeight, panelSurface, skinHeight } from './body.js';
import { ghEvalAtSW } from './greenhouse.js';
import { CubicSpline1D, clamp, cubicPts, emitSweep, emitWing, lerp, linspace, pchipPts, sstep5, vAdd, vCross, vLerp, vNorm, vScale, vSub } from './cad.js';

// Hinge line of the moving foil, inside its rounded nose. Model axes: x = w, y = h, z = s.
const REAR_WING_PIVOT = [0, 0.7105, 2.3300];
const FLAP_END = 0.7795;

// Sections, nose to tail: chord fraction, then metres along the outward normal. The moving foil is a slat with a
// nearly flat top and a deep belly. On the side blades both foils thin out.
const AFT_TOP = [[0.0187, 0.0045], [0.0415, 0.0066], [0.0772, 0.0083], [0.1593, 0.0088], [0.2779, 0.0061], [0.4125, 0.0021],
  [0.5482, -0.0006], [0.6910, -0.0013], [0.8374, 0.0005], [0.945, 0.0014]];
const AFT_BELLY = [[0.0036, -0.0051], [0.0256, -0.0107], [0.0711, -0.0153], [0.1330, -0.0199], [0.2298, -0.0258],
  [0.3291, -0.0297], [0.4299, -0.0316], [0.5311, -0.0314], [0.6318, -0.0293], [0.7308, -0.0251], [0.8271, -0.0189],
  [0.9196, -0.0108], [0.972, -0.0047]];
const FORE_TOP = [[0.0015, 0.0031], [0.0254, 0.0057], [0.1213, 0.0058], [0.2515, 0.0052], [0.4237, 0.0016],
  [0.6495, -0.0008], [0.8469, -0.0003], [0.95, 0.0007]];
const FORE_BELLY = [[0.0071, -0.0017], [0.0353, -0.0034], [0.1306, -0.0071], [0.3166, -0.0131], [0.5167, -0.0154],
  [0.7031, -0.0135], [0.8774, -0.0078], [0.965, -0.0032]];

// Closed profile, tail over the top to the nose and back underneath, with a rolled tail `lip` thick.
function profile(top, belly, chord, lip, count) {
  const r = lip / 2, yc = top.at(-1)[1] + 0.0003 - r, tail = [];
  for (const a of linspace(0.16, Math.PI / 2, 4)) tail.push([1 - r * (1 - Math.cos(a)) / chord, yc + r * Math.sin(a)]);
  const pts = [...tail, ...[...top].reverse(), [0, 0], ...belly, ...[...tail].reverse().map(([x, y]) => [x, 2 * yc - y])];
  const d = [0];
  for (let i = 1; i < pts.length; i++) {
    d.push(d[i - 1] + Math.hypot((pts[i][0] - pts[i - 1][0]) * chord, pts[i][1] - pts[i - 1][1]));
  }
  const cx = new CubicSpline1D(d, pts.map(p => p[0])), cy = new CubicSpline1D(d, pts.map(p => p[1]));
  // Spend the samples on length and on turning alike.
  const fine = linspace(0, d.at(-1), 1600), load = [0];
  for (let i = 1; i < fine.length; i++) {
    const a = Math.atan2(cy.deriv(fine[i - 1]), cx.deriv(fine[i - 1]) * chord);
    let turn = Math.atan2(cy.deriv(fine[i]), cx.deriv(fine[i]) * chord) - a;
    turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI));
    load.push(load[i - 1] + (fine[i] - fine[i - 1]) / (2 * chord) + Math.abs(turn) / (3 * Math.PI));
  }
  const out = [];
  for (let k = 0, i = 0; k < count; k++) {
    const want = load.at(-1) * k / (count - 1);
    while (i < load.length - 2 && load[i + 1] < want) i++;
    const u = lerp(fine[i], fine[i + 1], clamp((want - load[i]) / (load[i + 1] - load[i]), 0, 1));
    out.push([cx.eval(u), cy.eval(u)]);
  }
  return out;
}

// [nose s,w,h, tail s,w,h] from the centre line out to the corner and down the side.
const AFT = [
  [2.3171, 0, 0.7489, 2.5002, 0, 0.8189], [2.3169, 0.0498, 0.7472, 2.5002, 0.0499, 0.8172],
  [2.3165, 0.0996, 0.7429, 2.4999, 0.0996, 0.8129], [2.3158, 0.1494, 0.7371, 2.4994, 0.1494, 0.8071],
  [2.3148, 0.1992, 0.7307, 2.4985, 0.1991, 0.8007], [2.3133, 0.2590, 0.7239, 2.4967, 0.2587, 0.7939],
  [2.3107, 0.3386, 0.7177, 2.4935, 0.3383, 0.7877], [2.3065, 0.4382, 0.7136, 2.4883, 0.4380, 0.7835],
  [2.3013, 0.5377, 0.7117, 2.4824, 0.5379, 0.7817], [2.2946, 0.6372, 0.7101, 2.4757, 0.6379, 0.7803],
  [2.2877, 0.7172, 0.7079, 2.4700, 0.7176, 0.7782], [2.2813, 0.7764, 0.7051, 2.4642, 0.7759, 0.7755],
  [2.2761, 0.8175, 0.7025, 2.4586, 0.8163, 0.7729], [2.2704, 0.8570, 0.6997, 2.4519, 0.8561, 0.7697],
  [2.2648, 0.8905, 0.6964, 2.4441, 0.8921, 0.7655], [2.2586, 0.9227, 0.6901, 2.4342, 0.9280, 0.7572],
  [2.2528, 0.9488, 0.6804, 2.4248, 0.9563, 0.7445], [2.2466, 0.9727, 0.6659, 2.4154, 0.9808, 0.7252],
  [2.2400, 0.9923, 0.6471, 2.4060, 1.0005, 0.6996], [2.2330, 1.0054, 0.6252, 2.3965, 1.0154, 0.6704],
  [2.2259, 1.0126, 0.6011, 2.3872, 1.0260, 0.6397], [2.2188, 1.0171, 0.5757, 2.3782, 1.0331, 0.6086],
  [2.2116, 1.0218, 0.5501, 2.3699, 1.0378, 0.5780], [2.2045, 1.0263, 0.5244, 2.3620, 1.0406, 0.5471],
  [2.1976, 1.0291, 0.4987, 2.3545, 1.0420, 0.5147], [2.1909, 1.0297, 0.4730, 2.3469, 1.0420, 0.4808],
  [2.1847, 1.0272, 0.4473, 2.3391, 1.0396, 0.4475], [2.1788, 1.0170, 0.4216, 2.3308, 1.0342, 0.4169],
  [2.1728, 1.0024, 0.3954, 2.3220, 1.0273, 0.3891], [2.1654, 0.9920, 0.3678, 2.3129, 1.0218, 0.3628],
  [2.1569, 0.9882, 0.3388, 2.3036, 1.0186, 0.3368], [2.1484, 0.9874, 0.3090, 2.2945, 1.0165, 0.3099],
  [2.1407, 0.9869, 0.2790, 2.2856, 1.0148, 0.2816], [2.1338, 0.9861, 0.2495, 2.2771, 1.0127, 0.2524],
  [2.1280, 0.9843, 0.2210, 2.2693, 1.0099, 0.2227], [2.1243, 0.9819, 0.2002, 2.2637, 1.0069, 0.2001],
  // Under the slot the nose runs forward along the sill and down the front of the foot.
  [2.1200, 0.9804, 0.1805, 2.2597, 1.0063, 0.1870], [2.1140, 0.9796, 0.1680, 2.2565, 1.0056, 0.1760],
  [2.1000, 0.9778, 0.1607, 2.2539, 1.0053, 0.1680], [2.0740, 0.9748, 0.1590, 2.2512, 1.0050, 0.1608],
  [2.0500, 0.9722, 0.1570, 2.2489, 1.0048, 0.1540], [2.0455, 0.9712, 0.1500, 2.2462, 1.0047, 0.1455],
  [2.0424, 0.9704, 0.1365, 2.2423, 1.0043, 0.1335], [2.0340, 0.9690, 0.1140, 2.2369, 1.0035, 0.1178],
  [2.0263, 0.9676, 0.0900, 2.2304, 1.0029, 0.1000], [2.0208, 0.9667, 0.0725, 2.2249, 1.0025, 0.0895],
  [2.0185, 0.9663, 0.0655, 2.2204, 1.0024, 0.0848], [2.0172, 0.9661, 0.0612, 2.2159, 1.0023, 0.0818],
  [2.0168, 0.9661, 0.0590, 2.2124, 1.0023, 0.0797],
];
const FORE = [
  [2.2252, 0, 0.7422, 2.3060, 0, 0.7201], [2.2250, 0.0496, 0.7376, 2.3059, 0.0495, 0.7158],
  [2.2246, 0.0991, 0.7277, 2.3055, 0.0988, 0.7064], [2.2240, 0.1486, 0.7192, 2.3049, 0.1482, 0.6981],
  [2.2232, 0.1981, 0.7139, 2.3040, 0.1978, 0.6927], [2.2219, 0.2577, 0.7106, 2.3026, 0.2576, 0.6890],
  [2.2197, 0.3373, 0.7092, 2.3000, 0.3377, 0.6875], [2.2163, 0.4373, 0.7096, 2.2955, 0.4378, 0.6880],
  [2.2119, 0.5377, 0.7095, 2.2896, 0.5372, 0.6881], [2.2056, 0.6376, 0.7084, 2.2822, 0.6368, 0.6871],
  [2.1986, 0.7166, 0.7067, 2.2750, 0.7171, 0.6853], [2.1921, 0.7747, 0.7049, 2.2690, 0.7764, 0.6833],
  [2.1867, 0.8161, 0.7034, 2.2644, 0.8163, 0.6816], [2.1807, 0.8582, 0.7016, 2.2596, 0.8533, 0.6796],
  [2.1749, 0.8956, 0.6989, 2.2547, 0.8848, 0.6769], [2.1681, 0.9299, 0.6915, 2.2474, 0.9189, 0.6710],
  [2.1615, 0.9564, 0.6785, 2.2409, 0.9463, 0.6615], [2.1541, 0.9803, 0.6578, 2.2355, 0.9675, 0.6466],
  [2.1460, 0.9983, 0.6315, 2.2299, 0.9829, 0.6263], [2.1378, 1.0099, 0.6025, 2.2225, 0.9945, 0.6017],
  [2.1297, 1.0176, 0.5733, 2.2128, 1.0037, 0.5749], [2.1219, 1.0228, 0.5445, 2.2021, 1.0107, 0.5466],
  [2.1144, 1.0270, 0.5160, 2.1923, 1.0153, 0.5174], [2.1075, 1.0314, 0.4877, 2.1852, 1.0173, 0.4880],
  [2.1011, 1.0338, 0.4597, 2.1798, 1.0157, 0.4589], [2.0954, 1.0301, 0.4318, 2.1735, 1.0093, 0.4306],
  [2.0904, 1.0211, 0.4039, 2.1659, 0.9979, 0.4029], [2.0859, 1.0092, 0.3760, 2.1576, 0.9844, 0.3755],
  [2.0817, 0.9969, 0.3480, 2.1492, 0.9769, 0.3480], [2.0777, 0.9866, 0.3195, 2.1413, 0.9768, 0.3200],
  [2.0732, 0.9805, 0.2907, 2.1345, 0.9773, 0.2911], [2.0682, 0.9786, 0.2614, 2.1285, 0.9755, 0.2615],
  [2.0626, 0.9781, 0.2320, 2.1223, 0.9732, 0.2317], [2.0566, 0.9765, 0.2026, 2.1151, 0.9721, 0.2022],
  [2.0504, 0.9729, 0.1740, 2.1060, 0.9737, 0.1741], [2.0452, 0.9715, 0.1520, 2.1010, 0.9732, 0.1520],
  [2.0432, 0.9710, 0.1400, 2.0980, 0.9728, 0.1400],
];

// Rails through a table, by distance along the mid chord. `at` returns the frame of one section.
function rails(rows) {
  const mid = r => [(r[0] + r[3]) / 2, (r[1] + r[4]) / 2, (r[2] + r[5]) / 2], d = [0];
  for (let i = 1; i < rows.length; i++) d.push(d[i - 1] + Math.hypot(...vSub(mid(rows[i]), mid(rows[i - 1]))));
  const curve = rows[0].map((_, j) => cubicPts(rows.map((r, i) => [d[i], r[j]]), j % 3 === 1 ? null : 0));
  const at = t => {
    const r = curve.map(c => c.eval(t)), g = curve.map(c => c.deriv(t));
    const le = r.slice(0, 3), te = r.slice(3), span = [g[0] + g[3], g[1] + g[4], g[2] + g[5]];
    return { le, te, t, up: vNorm(vCross(vSub(te, le), span)), span: vNorm(span) };
  };
  return { d, at };
}

// Skin one foil between two distances. `shape` gives the thickness scale and the bow of a section along the span.
function blade(mesh, rail, section, from, to, { shape, near = null, fine = 0.012, coarse = 0.030, ...opts }) {
  const stops = [from];
  for (let t = from; t < to - 1e-6;) {
    const f = rail.at(t);
    // Short steps where the foil turns the corner and around the foot.
    let step = f.le[1] < 0.80 ? coarse : f.le[2] < 0.19 ? 0.0045 : fine;
    if (near !== null && Math.abs(t - near) < 0.024 + (t < near ? step : 0)) step = Math.min(step, t < near ? Math.max(0.0034, near - 0.024 - t) : 0.0034);
    t = Math.min(to, t + step);
    if (to - t < 0.3 * step) t = to;
    stops.push(t);
  }
  const stations = stops.map(t => {
    const f = rail.at(t), { scale = 1, bow = 0, own, shift = null } = shape(f);
    const ring = own ? own() : section.map(([x, y]) => {
      const p = vLerp(f.le, f.te, x), b = bow * Math.sin(Math.PI * clamp(x, 0, 1) ** 1.05);
      const k = shift ? shift(x) : 0;
      return [p[0] + f.up[0] * y * scale + f.span[0] * k, p[1] + f.up[1] * y * scale + f.span[1] * k, p[2] + f.up[2] * y * scale + f.span[2] * k + b];
    });
    return { ring, le: f.le, te: f.te };
  });
  emitWing(mesh, stations, { zone: ZONE.CARBON, ...opts });
}

// Foot of the side blades: below the slot the aft blade runs on unchanged and a plate of even thickness extends it
// forward, with a round edge along the bottom of the slot and down its own front. Both are heights over one sheet, so the
// plate is flush with the blade (003, 004, 006).
const FOOT_TOP = 0.2002;
const FOOT_EDGE = AFT.filter(r => r[2] <= 0.2211 && r[1] > 0.9).map(r => r.slice(0, 3));
const footNose = h => [2.1243 + (h - FOOT_TOP) * 0.208, 0.9819 + (h - FOOT_TOP) * 0.0635];
const footTail = h => [2.2637 + (h - FOOT_TOP) * 0.322, 1.0069 + (h - FOOT_TOP) * 0.037];
function footRing(section, le, te, scale, closing, bow) {
  const nose = section.reduce((b, p, i) => (p[0] < section[b][0] ? i : b), 0);
  const side = pts => pchipPts(pts.map(([x, y]) => [x, y]).sort((a, b) => a[0] - b[0]).filter((q, i, all) => i === 0 || q[0] > all[i - 1][0] + 1e-5));
  const body = section.filter(([x]) => x < 0.97);
  const top = side([...body.filter((_, i) => section.indexOf(body[i]) <= nose)]), belly = side([...body.filter((_, i) => section.indexOf(body[i]) >= nose)]);
  const edgeAt = (s, h) => {
    let best = Infinity;
    for (let i = 1; i < FOOT_EDGE.length; i++) {
      const a = FOOT_EDGE[i - 1], b = FOOT_EDGE[i], ds = b[0] - a[0], dh = b[2] - a[2];
      const t = clamp(((s - a[0]) * ds + (h - a[2]) * dh) / (ds * ds + dh * dh), 0, 1);
      best = Math.min(best, Math.hypot(s - a[0] - ds * t, h - a[2] - dh * t));
    }
    return best;
  };
  return section.map(([x, y], i) => {
    const p = vLerp(le, te, x), [ns, nw] = footNose(p[2]), [ts, tw] = footTail(p[2]);
    const u = (p[0] - ns) / (ts - ns), ahead = Math.max(0, ns - p[0]), reach = Math.max(0.02, ns - le[0]), slope = (tw - nw) / (ts - ns);
    // ahead of the blade the sheet eases over to the measured front edge
    const front = nw - slope * reach, bend = (le[1] - front) * sstep5(0.03, 0.06, ns - le[0]);
    const w = u >= 0 ? lerp(nw, tw, u) : nw - slope * ahead + bend * (ahead / reach) ** 2;
    const d = Math.min(1, edgeAt(p[0], p[2]) / 0.0048), round = Math.sqrt(1 - (1 - d) ** 2);
    const keep = 1 - sstep5(0.25, 0.75, u), up = i <= nose;
    let off = x >= 0.97 ? y : u <= 0 ? 0 : (up ? top : belly).eval(Math.min(u, 0.97));
    off *= scale;
    const plate = (up ? 0.0040 : -0.0062) * round * keep;
    // soft maximum of blade and plate
    const k = 0.0011, a = Math.abs(off), b = Math.abs(plate), m = Math.max(k - Math.abs(a - b), 0) / k;
    const thick = keep > 0 ? Math.max(a, b) + m * m * k / 4 * round : a;
    const along = bow * Math.sin(Math.PI * clamp(x, 0, 1) ** 1.05), own = x >= 0.97 ? lerp(w, p[1], 0) : w;
    return [p[0], own + (up ? 1 : -1) * (x >= 0.97 ? (up ? off : -off) : thick) * lerp(0.02, 1, closing), p[2] + along];
  });
}

function addFoils(mesh) {
  const aftRail = rails(AFT), foreRail = rails(FORE);
  const aftSection = profile(AFT_TOP, AFT_BELLY, 0.184, 0.0030, 61);
  const foreSection = profile(FORE_TOP, FORE_BELLY, 0.080, 0.0022, 45);
  const end = aftRail.d.at(-1);
  const aftShape = f => {
    const { le, t } = f;
    const side = sstep5(0.84, 1.0, le[1]);
    const left = clamp((end - t) / 0.0105, 0, 1);
    const closing = Math.sqrt(1 - (1 - left) ** 2);
    const bow = -0.0080 * (1 - sstep5(0.058, 0.120, le[2]));
    if (le[2] < FOOT_TOP - 0.0005 && le[1] > 0.9) return { own: () => footRing(aftSection, le, f.te, 0.44, closing, bow) };
    return { scale: lerp(1, 0.44, side) * lerp(0.02, 1, closing), bow };
  };
  // The fixed foil runs into the plate of the foot and ends inside it.
  const foreShape = ({ le }) => ({ scale: lerp(1, 0.8, sstep5(0.84, 1.0, le[1])) * lerp(0.42, 1, sstep5(0.152, 0.172, le[2])) });
  const stop = w => {
    let a = 0, b = end;
    for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (aftRail.at(m).te[1] < w) a = m; else b = m; if (m > 1.2) b = m; }
    return (a + b) / 2;
  };
  // The joint between the moving foil and its fixed ends is spanwise of the outer supports.
  const joint = stop(FLAP_END);
  blade(mesh, foreRail, foreSection, 0, foreRail.d.at(-1), { shape: foreShape, capStart: false });
  // Its slot is 9 mm wide from the nose to two thirds of the chord and closes to a hairline at the tail (008, 009).
  const slot = sign => f => {
    const near = 1 - sstep5(0.0005, 0.020, Math.abs(f.t - joint));
    return { ...aftShape(f), shift: x => sign * near * lerp(0.0036, 0, sstep5(0.60, 0.80, x)) };
  };
  blade(mesh, aftRail, aftSection, 0, joint - 0.0009, { shape: slot(-1), near: joint, capStart: false, part: PKG.PART.REAR_FLAP });
  blade(mesh, aftRail, aftSection, joint + 0.0009, end, { shape: slot(1), near: joint, capEnd: false });
  // a dark core in the slot, on the fixed side
  const inner = aftSection.filter(([x]) => x < 0.80).map(([x, y]) => [x, y]);
  emitWing(mesh, [joint - 0.006, joint + 0.006].map(t => {
    const f = aftRail.at(t), ring = [...inner, inner[0]].map(([x, y]) => {
      const p = vLerp(f.le, f.te, lerp(0.03, 0.995, x));
      return vAdd(p, vScale(f.up, lerp(-0.010, y, 0.80)));
    });
    return { ring, le: f.le, te: f.te };
  }), { zone: ZONE.TRIM, ao: 0.4 });
}

// Centre line of the light bar in the beam's trailing edge.
const lightBar = w => [2.2909 + 0.1226 * (w - 0.7097), w, 0.3355 + 0.1894 * (w - 0.7097)];

// The beam under the returns: a thick plate with a rounded nose that closes the slot between the two blades. Its tail
// is a formed ledge: a soft top edge, a pocket that holds the light bar, a lower lip and a short upright face below it.
// [metres aft of the bar, metres above it] around the ledge; then fractions of the chord ahead of the bar.
const LEDGE = [[-0.0062, -0.0175], [-0.0050, -0.0135], [-0.0044, -0.0112], [-0.0044, -0.0100], [-0.0048, -0.0092],
  [-0.0055, -0.0076], [-0.0058, -0.0050], [-0.0060, -0.0010], [-0.0066, 0.0014], [-0.0078, 0.0028],
  [-0.0090, 0.0035], [-0.0098, 0.0043], [-0.0106, 0.0051], [-0.0120, 0.0056]];
const BEAM_TOP = [[0.12, 0.0054], [0.22, 0.0046], [0.38, 0.0026], [0.55, -0.0008], [0.72, -0.0050], [0.86, -0.0094],
  [0.945, -0.0135], [0.985, -0.0180]];
const BEAM_BELLY = [[0.986, -0.0300], [0.95, -0.0366], [0.88, -0.0405], [0.76, -0.0417], [0.60, -0.0398], [0.42, -0.0356],
  [0.22, -0.0303], [0.105, -0.0270]];
const LEDGE_END = [[-0.0120, -0.0262], [-0.0100, -0.0254], [-0.0088, -0.0240], [-0.0078, -0.0220], [-0.0066, -0.0185]];
const beamChord = pchipPts([[0.62, 0.136], [0.721, 0.142], [0.762, 0.1465], [0.826, 0.1524], [0.888, 0.1556], [0.955, 0.159], [1.0, 0.161]]);
function addBeam(mesh) {
  const outline = [...BEAM_TOP, [1, -0.0240], ...BEAM_BELLY], d = [0];
  for (let i = 1; i < outline.length; i++) {
    d.push(d[i - 1] + Math.hypot((outline[i][0] - outline[i - 1][0]) * 0.15, outline[i][1] - outline[i - 1][1]));
  }
  const cx = new CubicSpline1D(d, outline.map(p => p[0])), cy = new CubicSpline1D(d, outline.map(p => p[1]));
  const body = linspace(0, d.at(-1), 45).map(t => [cx.eval(t), cy.eval(t)]);
  const stations = [...linspace(0.698, 0.935, 19), ...linspace(0.942, 0.990, 12)].map(w => {
    const [s, , h] = lightBar(w), c = beamChord.eval(w), near = sstep5(0.935, 0.990, w);
    // The top sweeps up into the blade; the tail runs on a little further to meet the blade's hollow inner face.
    const at = (x, y) => {
      const f = clamp(-x / c, 0, 1), top = clamp((y + 0.02) / 0.014, 0, 1) * sstep5(0.05, 0.25, f);
      return [s + x, w + 0.011 * near * (1 - f), h + y + 0.014 * near * near * top];
    };
    const ring = [...LEDGE.map(([x, y]) => at(x, y)), ...body.map(([x, y]) => at(-c * x, y)), ...LEDGE_END.map(([x, y]) => at(x, y))];
    return { ring, te: ring[0], le: ring[LEDGE.length + 24] };
  });
  emitWing(mesh, stations, { zone: ZONE.CARBON });
}

// A support lofted along s: closed sections with a rounded crown, walls that flare into a filleted foot, and a
// rounded tail edge that lifts off behind the foot.
function pylon(mesh, { stations, crown, floor, half, flare, fillet, lift }) {
  const sections = stations.map(s => {
    const [w, top] = crown(s), b = half(s), [inner, outer] = flare(s), round = lift(s);
    const lo = floor(s, w), r = Math.min(b, Math.max(0.0003, (top - lo) * 0.5)), knee = top - r;
    const side = (sign, out, soft) => linspace(0, 1, 17).map(q => {
      const foot = floor(s, w + sign * (b + out)), h = lerp(Math.min(foot, knee), knee, q ** 1.5);
      const x = clamp((h - foot) / Math.max(0.0005, Math.min(soft, knee - foot)), 0, 1);
      const y = clamp((h - lo) / Math.max(0.0005, Math.min(b, knee - lo)), 0, 1);
      const tail = lerp(1, Math.sqrt(1 - (1 - y) ** 2), round);
      return [s, w + sign * (b * tail + out * (1 - Math.sqrt(1 - (1 - x) ** 2))), h];
    });
    const arc = linspace(Math.PI, 0, 15).slice(1, -1).map(a => [s, w + b * Math.cos(a), knee + r * Math.sin(a)]);
    const ring = [[s, w, lo], ...side(-1, inner, fillet[0]), ...arc, ...side(1, outer, fillet[1]).reverse(), [s, w, lo]];
    return { ring, te: ring[0], le: [s, w, top] };
  });
  emitWing(mesh, sections, { zone: ZONE.CARBON });
}

// Inner support: a broad panel that springs from the carbon tail, passes over the fixed foil and carries the hinge of the
// moving one. Wide concave feet run down to the deck on both sides and end flush with the lip of the tail, where the
// tail edge starts up to the hinge in one hollow sweep (006 x 007 x 008).
const PYLON_NOSE = 1.9652, PYLON_LIP = 2.2338, PYLON_W = 0.1378;
function addInnerPylon(mesh) {
  const crown = pchipPts([[1.9650, 0.6560], [1.9800, 0.6700], [2.0040, 0.6925], [2.0220, 0.7090], [2.0392, 0.7237],
    [2.0534, 0.7324], [2.0704, 0.7393], [2.0988, 0.7448], [2.1272, 0.7472], [2.1840, 0.7486], [2.2862, 0.7499],
    [2.3300, 0.7475], [2.3480, 0.7430], [2.3540, 0.7330]]);
  // Tail edge by height; below 0.59 it is the edge of the lip.
  const tail = cubicPts([[0.5450, PYLON_LIP], [0.5650, PYLON_LIP], [0.5800, PYLON_LIP], [0.5920, 2.2344], [0.6073, 2.2395], [0.6233, 2.2490], [0.6403, 2.2630],
    [0.6628, 2.2880], [0.6859, 2.3180], [0.7004, 2.3360], [0.7150, 2.3490], [0.7230, 2.3535]]);
  const deck = (s, w) => (Math.abs(w) < greenhouseEdge(s).w ? ghEvalAtSW(s, w).h : skinHeight(Math.min(s, 2.19), w));
  const lift = deck(PYLON_NOSE, PYLON_W) + 0.0017 - 0.6560;
  const top = s => crown.eval(s) + lift * (1 - sstep5(1.975, 2.06, s));
  // The blade leans inboard: broad at the deck (013 and 005 outline it within 2 mm), narrow at the crown (its light in 008 and 013).
  const nose = s => Math.sqrt(1 - (1 - clamp((s - PYLON_NOSE) / 0.090, 0, 1)) ** 2), aft = s => sstep5(2.11, 2.2338, s);
  const wall = (s, sign, k) => {
    const low = sign > 0 ? 0.1545 : 0.1180, high = sign > 0 ? 0.1385 : lerp(0.1212, 0.1245, sstep5(2.20, 2.30, s));
    return sign * (lerp(low, high, sstep5(0, 1, k) * .5 + k * .5) - PYLON_W);
  };
  const half = s => 0.0085 * nose(s);
  const spread = s => sstep5(1.962, 2.050, s);
  const SIDE = [{ sign: 1, out: s => lerp(0.0048, 0.0120, aft(s)), soft: s => lerp(0.0110, 0.0240, aft(s)) },
    { sign: -1, out: s => lerp(0.0058, 0.0270, aft(s)), soft: s => lerp(0.0120, 0.0480, aft(s)) }];
  const N = 46, rs = linspace(0, 1, N).map(x => x ** 1.35);
  const faces = SIDE.map(({ sign, out, soft }) => {
    const footW = s => PYLON_W + sign * (wall(s, sign, 0) * nose(s) + out(s) * spread(s));
    const foot = s => deck(Math.min(s, PYLON_LIP), footW(Math.min(s, PYLON_LIP))) - 0.0006;
    const lipFoot = foot(PYLON_LIP);
    const edge = q => { const h = lerp(lipFoot, 0.7230, q); return [tail.eval(h), h]; };
    const base = r => { const s = lerp(PYLON_NOSE, PYLON_LIP, r); return [s, foot(s)]; };
    const ridge = r => { const s = lerp(PYLON_NOSE, 2.3535, r); return [s, top(s)]; };
    const c00 = base(0), c10 = ridge(0), c01 = edge(0), c11 = edge(1);
    return (q, r) => {
      const b = base(r), t = ridge(r), e = edge(q), g = vLerp([...c00, 0], [...c10, 0], q);
      const at = i => (1 - q) * b[i] + q * t[i] + (1 - r) * g[i] + r * e[i]
        - ((1 - q) * (1 - r) * c00[i] + q * (1 - r) * c10[i] + (1 - q) * r * c01[i] + q * r * c11[i]);
      const sAt = at(0), b0 = half(sAt), hAt = Math.min(at(1), top(clamp(sAt, 1.965, 2.354)));
      const under = Math.max(0, top(clamp(sAt, 1.965, 2.354)) - hAt);
      const round = Math.sqrt(1 - (1 - Math.min(1, under / Math.max(1e-4, b0))) ** 2);
      const sFoot = Math.min(sAt, PYLON_LIP), low = foot(sAt), x = clamp((hAt - low) / soft(sFoot), 0, 1);
      const flare = out(sFoot) * spread(sFoot) * (1 - Math.sqrt(1 - (1 - x) ** 2)) * Math.min(1, round * 3);
      const ground = deck(sFoot, PYLON_W), k = clamp((hAt - ground) / Math.max(.02, top(clamp(sAt, 1.965, 2.354)) - ground), 0, 1), face = wall(sAt, sign, k), mid = (wall(sAt, 1, k) - wall(sAt, -1, k)) / 2;
      return [sAt, PYLON_W + sign * ((face - sign * mid) * nose(sAt) * round + sign * mid * nose(sAt) + flare), hAt];
    };
  });
  const qs = [...linspace(0, 0.34, 20), ...linspace(0.34, 0.86, 12).slice(1), ...linspace(0.86, 1, 14).slice(1).map(q => 1 - (1 - q) * Math.sqrt(1 - q) / Math.sqrt(0.14))];
  const stations = qs.map(q => {
    const outer = rs.map(r => faces[0](q, r)), inner = rs.map(r => faces[1](q, r)), a = outer.at(-1), b = inner.at(-1);
    const back = vNorm([1, 0, -0.45 * sstep5(0.1, 0.4, q)]);
    const close = linspace(0, Math.PI, 11).slice(1, -1).map(g => {
      const e = 0.30, y = Math.cos(g), z = Math.sin(g);
      const p = vLerp(a, b, 0.5 - 0.5 * Math.sign(y) * Math.abs(y) ** e);
      return vAdd(p, vScale(back, 0.0016 * z ** e));
    });
    const ring = [...outer, ...close, ...inner.reverse()];
    return { ring, le: ring[0], te: a };
  });
  emitWing(mesh, stations, { zone: ZONE.CARBON, capStart: false, capEnd: false });

  // Joint across both feet, one finger ahead of the lip, and the bolts beside it.
  for (const [i, face] of faces.entries()) {
    const at = (q, s0) => {
      let lo = 0, hi = 1;
      for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (face(q, m)[0] < s0) lo = m; else hi = m; }
      return face(q, (lo + hi) / 2);
    };
    const normal = (q, s0) => {
      const a = vSub(at(q + 0.004, s0), at(Math.max(0, q - 0.004), s0)), b = vSub(at(q, s0 + 0.002), at(q, s0 - 0.002));
      const n = vNorm(vCross(a, b));
      return n[1] * SIDE[i].sign < 0 ? vScale(n, -1) : n;
    };
    const frames = linspace(0.004, 0.40, 26).map(q => ({ p: at(q, PYLON_LIP - 0.0150 + 0.002 * q), n: normal(q, PYLON_LIP - 0.0150) }));
    emitWing(mesh, frames.map(({ p, n }) => {
      const c = vAdd(p, vScale(n, 0.00025)), d = [0.00055, 0, 0], u = vScale(n, 0.0002);
      const ring = [vAdd(c, d), vAdd(c, u), vSub(c, d), vSub(c, u), vAdd(c, d)];
      return { ring, le: ring[2], te: ring[0] };
    }), { zone: ZONE.TRIM, ao: 0.3 });
    const q0 = i === 0 ? 0.055 : 0.020, c = at(q0, i === 0 ? 2.2060 : 2.1960), n = normal(q0, i === 0 ? 2.2060 : 2.1960);
    const e = vNorm(vCross([0, 1, 0], n)), f = vCross(n, e);
    const ring = (r, z) => linspace(0, 2 * Math.PI, 25).map(g => vAdd(vAdd(c, vScale(n, z)), vAdd(vScale(e, r * Math.cos(g)), vScale(f, r * Math.sin(g)))));
    const disc = (rows, zone) => emitWing(mesh, rows.map(([r, z]) => { const k = ring(r, z); return { ring: k, le: k[12], te: k[0] }; }), { zone, ao: 0.5, capStart: false, capEnd: false });
    disc([[0.0040, -0.0010], [0.0040, 0.0006], [0.0031, 0.0007], [0.0030, 0.0005]], ZONE.TRIM);
    disc([[0.0030, 0.0004], [0.0024, 0.0010], [0.0002, 0.0011]], ZONE.METAL);
  }

  // Hinge of the moving foil: a pin between two cheeks on the inner side of the panel (009: w 0.1165 to 0.137).
  const pin = [2.3440, 0.7150];
  emitSweep(mesh, linspace(0.1165, 0.1400, 5).map(w => [pin[0], w, pin[1]]),
    (_, a) => [0.0042 * Math.cos(a), 0.0042 * Math.sin(a)], { zone: ZONE.METAL, nSect: 24 });
  for (const [w, reach] of [[0.1178, 0.0150], [0.1268, 0.0150]]) {
    const cheek = [-0.0013, 0.0013].map(d => linspace(0, 2 * Math.PI, 33).map(a => {
      const up = Math.sin(a) > 0 ? 1 + reach / 0.0072 * Math.max(0, Math.sin(a)) ** 2 : 1;
      return [pin[0] + 0.0066 * Math.cos(a), w + d, pin[1] + 0.0066 * Math.sin(a) * up];
    }));
    const rows = [cheek[0].map(p => [lerp(pin[0], p[0], 0.02), p[1], lerp(pin[1], p[2], 0.02)]), cheek[0], cheek[1],
      cheek[1].map(p => [lerp(pin[0], p[0], 0.02), p[1], lerp(pin[1], p[2], 0.02)])];
    emitWing(mesh, rows.map(r => ({ ring: r, le: r[16], te: r[0] })), { zone: ZONE.TRIM, capStart: false, capEnd: false });
  }
}

// Outer support: a thin blade that springs from a leaf-shaped pad on the rear fender, carries the fixed foil and runs on over
// it as a low fin to the moving one. Plan of the pad and the fin from 005, the heights from 004, the pad's tip and the
// tail edge from 007 and 009.
const LEAF_IN = pchipPts([[2.0642, .7932], [2.0645, .7900], [2.0650, .7882], [2.0660, .7855], [2.0680, .7820], [2.0706, .7787], [2.0750, .7750], [2.0808, .7721], [2.0953, .7702], [2.1099, .7716], [2.1274, .7766],
  [2.1451, .7842], [2.1569, .7902], [2.1674, .7972], [2.1744, .8052], [2.1785, .8120], [2.1802, .8146]]);
const LEAF_OUT = pchipPts([[2.0642, .7936], [2.0648, .7960], [2.0655, .7978], [2.0668, .8002], [2.0690, .8039], [2.0722, .8082], [2.0808, .8170], [2.0953, .8250], [2.1129, .8297], [2.1305, .8315],
  [2.1450, .8304], [2.1540, .8283], [2.1650, .8248], [2.1730, .8205], [2.1780, .8168], [2.1802, .8146]]);
const FIN_LINE = pchipPts([[2.0635, .7900], [2.0942, .7952], [2.1114, .7990], [2.1265, .8023], [2.1436, .8060], [2.1608, .8099], [2.1835, .8152], [2.2201, .8243],
  [2.2619, .8345], [2.2940, .8432], [2.3290, .8520]]);
const FIN_TOP = pchipPts([[2.0900, .6740], [2.0942, .6800], [2.1020, .6835], [2.1114, .6885], [2.1190, .6955], [2.1265, .7030], [2.1350, .7105], [2.1436, .7158], [2.1608, .7202],
  [2.1835, .7216], [2.2201, .7225], [2.2619, .7230], [2.2940, .7246], [2.3290, .7284]]);
// Tail edge of the blade by height; past the fixed foil the fin's lower edge by station.
const BLADE_TAIL = pchipPts([[.6200, 2.1803], [.6260, 2.1808], [.6320, 2.1822], [.6423, 2.1850], [.6560, 2.1882], [.6662, 2.1925], [.6733, 2.2000], [.6800, 2.2090], [.6870, 2.2220]]);
const FIN_UNDER = pchipPts([[2.2220, .6860], [2.2400, .6815], [2.2520, .6790], [2.2620, .6800], [2.2668, .6840], [2.2700, .6870], [2.2740, .6935], [2.2790, .7010], [2.2900, .7080], [2.3290, .7230]]);
const FIN_AFT = pchipPts([[.6800, 2.2620], [.6840, 2.2668], [.6870, 2.2700], [.6935, 2.2740], [.7010, 2.2790], [.7080, 2.2900]]);
const FOIL_BELLY = pchipPts([[2.1500, .7150], [2.1870, .7025], [2.1950, .6940], [2.2000, .6910], [2.2100, .6845], [2.2200, .6790], [2.2500, .6770], [2.2640, .6800], [2.3300, .6800]]); // at the blade
function addOuterSupport(mesh) {
  const skin = (s, w) => skinHeight(Math.min(s, 2.185), w);
  // Station where the crown is as high over the skin as the pad's hollow reaches at the nose.
  const soft0 = .0300;
  let nose = 2.1000, high = 2.1300;
  for (let k = 0; k < 30; k++) { const m = (nose + high) / 2; if (FIN_TOP.eval(m) - skin(m, FIN_LINE.eval(m)) < soft0) nose = m; else high = m; }
  const plan = s => { const x = clamp((s - nose + .0005) / .030, 0, 1); return Math.sqrt(x * (2 - x)); };
  const half = s => .0086 * plan(s) * lerp(1, .10, sstep5(2.245, 2.330, s) ** 1.2);
  const underTail = s => {
    let lo = .6000, hi = .6870;
    for (let k = 0; k < 26; k++) { const m = (lo + hi) / 2; if (BLADE_TAIL.eval(m) < s) lo = m; else hi = m; }
    return (lo + hi) / 2;
  };
  // Half breadth of the blade; it thins to its tail edge, and over the foil to the fin's lower aft edge.
  const taper = (d, reach) => { const x = clamp(d / reach, 0, 1); return Math.sqrt(x * (2 - x)) * lerp(.55, 1, sstep5(0, 1, x)); };
  const wall = (s, h) => {
    const top = FIN_TOP.eval(s), round = .0135, x = clamp((h - (top - round)) / round, 0, 1);
    const blade = taper(BLADE_TAIL.eval(clamp(h, .600, .687)) - s, .075), fin = h < .700 ? taper(FIN_AFT.eval(clamp(h, .680, .708)) - s, .050) : 1;
    return half(s) * Math.sqrt(1 - x * x) * lerp(blade, lerp(fin, 1, sstep5(.696, .706, h)), sstep5(0, .006, h - FOIL_BELLY.eval(s)));
  };
  const N = 28;
  const section = s => {
    const w = FIN_LINE.eval(s), top = FIN_TOP.eval(s), lo = s < 2.1810 ? skin(s, w) - .004 : s < 2.2220 ? underTail(s) : FIN_UNDER.eval(s);
    const hs = linspace(0, 1, N).map(q => lerp(lo, top, .5 - .5 * Math.cos(Math.PI * q)));
    const side = sign => hs.map(h => [s, w + sign * wall(s, h), h]);
    const left = side(-1), right = side(1);
    return { ring: [...left, ...right.slice(0, -1).reverse()], te: left[0], le: left.at(-1) };
  };
  const stations = [...linspace(0, 1, 18).map(x => lerp(nose, 2.160, x ** 1.6)), ...linspace(2.160, 2.1790, 6).slice(1), ...linspace(2.1790, 2.2220, 24).slice(1), ...linspace(2.2220, 2.2900, 18).slice(1), ...linspace(2.2900, 2.3285, 8).slice(1)];
  emitWing(mesh, stations.map(section), { zone: ZONE.CARBON });

  // The pad: a low rounded edge on the skin, rising in one hollow sweep into the blade all round.
  const side = (table, sign) => {
    const pts = linspace(0, 1, 400).map(q => { const s = lerp(2.0642, 2.1802, q * q * (3 - 2 * q)); return [s, table.eval(s)]; }), d = [0];
    for (let i = 1; i < pts.length; i++) d.push(d[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    const ps = pchipPts(d.map((x, i) => [x, pts[i][0]]).filter((q, i) => i === 0 || d[i] > d[i - 1])), pw = pchipPts(d.map((x, i) => [x, pts[i][1]]).filter((q, i) => i === 0 || d[i] > d[i - 1]));
    return a => {
      const o = [ps.eval(a * d.at(-1)), pw.eval(a * d.at(-1))], soft = lerp(soft0, sign < 0 ? .0350 : .0290, sstep5(0, .4, a));
      const s = lerp(nose, 2.1840, a ** 1.25), h = Math.min(skin(Math.min(s, 2.1800), FIN_LINE.eval(s)) + soft, FIN_TOP.eval(s));
      return { o, wall: [s, FIN_LINE.eval(s) + sign * Math.max(0, wall(s, h) - .0003), h], p: lerp(1.36, 2.1, sstep5(.05, .5, a)) };
    };
  };
  const inner = side(LEAF_IN, -1), outer = side(LEAF_OUT, 1), as = linspace(0, 1, 32);
  const around = [...[...as].reverse().map(inner), ...as.slice(1).map(outer)];
  const lip = .0011, rows = [[0, -.0030], [0, lip * .35], [.004, lip * .8], [.012, lip]];
  for (const g of linspace(.08, 1, 15)) rows.push([Math.sin(g * Math.PI / 2), null]);
  const rings = rows.map(([x, lift]) => around.map(({ o, wall: top, p }) => {
    const s = lerp(o[0], top[0], x), w = lerp(o[1], top[1], x), base = skin(Math.min(s, 2.1830), w);
    if (lift !== null) return [s, w, base + lift];
    const y = 1 - (1 - x ** p) ** (1 / p);
    return [s, w, lerp(base + lip, top[2], y)];
  }));
  emitWing(mesh, rings.map(r => ({ ring: r, te: r[0], le: r[as.length - 1] })), { zone: ZONE.CARBON, capStart: false, capEnd: false });
  // two small screws on the inner face (009)
  for (const [s, h] of [[2.1745, .6400], [2.2640, .6905]]) {
    const w = FIN_LINE.eval(s) - wall(s, h) - (h < .65 ? .0016 : 0);
    const disc = [[.0024, -.0010], [.0024, .0007], [.0016, .0010], [.0001, .0010]].map(([r, z]) => linspace(0, 2 * Math.PI, 17).map(g => [s + r * Math.cos(g), w - z, h + r * Math.sin(g)]));
    emitWing(mesh, disc.map(r => ({ ring: r, le: r[8], te: r[0] })), { zone: ZONE.METAL, capStart: false, capEnd: false });
  }
}

function addSupports(mesh) {
  addInnerPylon(mesh);
  addOuterSupport(mesh);
}

// The stay crosses the daylight gap from the fixed blade to the tail of the rear fender: a flat 25 mm blade, 5.5 mm thick
// (004, 005, 008, 009). On the fender it ends in a black plate let into the flank that wraps round the rim; a smaller plate
// backs it on the wing.
function addStay(mesh) {
  const flank = panelSurface('fenderR'), [u0, u1, v0, v1] = flank.domain, H = .4730;
  let su = 0, sv = 0;
  const onFlank = (s, h) => {
    let best = Infinity, u = su, v = sv;
    if (!su) for (const a of linspace(lerp(u0, u1, .6), u1, 60)) for (const c of linspace(v0, v1, 80)) {
      const p = flank.frame(a, c).p, d = Math.hypot(p[0] - s, p[2] - h) + (p[1] < .9 ? 1 : 0);
      if (d < best) { best = d; u = a; v = c; }
    }
    let f = flank.frame(u, v);
    for (let k = 0; k < 12; k++) {
      const ds = s - f.p[0], dh = h - f.p[2], det = f.su[0] * f.sv[2] - f.su[2] * f.sv[0];
      if (Math.abs(ds) + Math.abs(dh) < 1e-7 || Math.abs(det) < 1e-9) break;
      u += (ds * f.sv[2] - dh * f.sv[0]) / det; v += (dh * f.su[0] - ds * f.su[2]) / det;
      f = flank.frame(u, v);
    }
    su = u; sv = v;
    return { p: f.p, n: f.n[1] < 0 ? vScale(f.n, -1) : f.n };
  };
  // plate: height above the middle by station along its face, round the rim and forward again on the inside
  const rimS = h => 2.1192 + .42 * (h - .4730), halfH = .0163, corner = .0086, front = 2.0818, thick = .0066;
  const rows = [];
  const N = 22;
  for (const j of linspace(-1, 1, N * 2 + 1)) {
    const z = Math.sign(j) * halfH * Math.sin(Math.abs(j) * Math.PI / 2), h = H + z, over = Math.max(0, Math.abs(z) - (halfH - corner));
    const s0 = front + corner - Math.sqrt(Math.max(0, corner * corner - over * over)), s1 = rimS(h);
    const edge = Math.sqrt(Math.max(0, 1 - Math.max(0, (Math.abs(z) - halfH + .0012) / .0012) ** 2)), path = [];
    const face = onFlank(lerp(s0, s1, .5), h), aft = onFlank(s1 - .0006, h), n = face.n, inward = vScale(aft.n, -1);
    const fs = [0, .012, .035, .1, .3, .6, 1];
    for (const f of fs) {
      const s = lerp(s0, s1 - .0012, f), q = onFlank(s, h), e = Math.min(1, f / .035);
      path.push(vAdd(q.p, vScale(q.n, lerp(-.0035, .0010, Math.sqrt(e * (2 - e))) * edge - .0035 * (1 - edge))));
    }
    const mid = vAdd(aft.p, vScale(inward, thick / 2 - .0010)), r = thick / 2;
    for (const g of linspace(0, Math.PI, 9).slice(1, -1)) path.push(vAdd(vAdd(mid, vScale(inward, -r * Math.cos(g))), [.0012 + .0020 * Math.sin(g) * lerp(.3, 1, edge), 0, 0]));
    for (const back of [0, .006, .014]) path.push(vAdd(vAdd(mid, vScale(inward, r)), [-back, 0, 0]));
    rows.push(path);
  }
  const ids0 = mesh.vertexCount, tri0 = mesh.i.length, K = rows[0].length;
  const normal = (i, k) => {
    const a = rows[Math.max(0, i - 1)][k], b = rows[Math.min(rows.length - 1, i + 1)][k], c = rows[i][Math.max(0, k - 1)], d = rows[i][Math.min(K - 1, k + 1)];
    const n = vCross(vSub(b, a), vSub(d, c));
    return Math.hypot(...n) > 1e-14 ? vNorm(n) : [0, 1, 0];
  };
  const out = normal(N, 4)[1] < 0 ? -1 : 1;
  const ids = rows.map((r, i) => r.map((p, k) => mesh.v(p, vScale(normal(i, k), out), ZONE.TRIM, .9)));
  for (let i = 1; i < rows.length; i++) for (let k = 1; k < K; k++) {
    const q = [ids[i - 1][k - 1], ids[i][k - 1], ids[i][k], ids[i - 1][k]];
    if (out < 0) q.reverse();
    mesh.quad(...q);
  }
  mesh.mirrorRange(ids0, tri0);

  // blade of the stay
  const LE = [[2.0925, .9885], [2.1118, 1.0280]], TE = [[2.1198, .9870], [2.1360, 1.0240]];
  emitWing(mesh, linspace(0, 1, 7).map(t => {
    const a = [lerp(LE[0][0], LE[1][0], t), lerp(LE[0][1], LE[1][1], t)], b = [lerp(TE[0][0], TE[1][0], t), lerp(TE[0][1], TE[1][1], t)];
    const ring = linspace(0, 2 * Math.PI, 33).map(g => {
      const e = Math.cos(g), x = .5 - .5 * Math.sign(e) * Math.abs(e) ** .55, y = Math.sign(Math.sin(g)) * Math.abs(Math.sin(g)) ** .7;
      return [lerp(a[0], b[0], x), lerp(a[1], b[1], x), H + .00275 * y];
    });
    return { ring, le: [a[0], a[1], H], te: [b[0], b[1], H] };
  }), { zone: ZONE.CARBON });
  const pad = (centre, n, along, ds, dh, back, thickness) => {
    const up = vCross(along, n);
    const ring = (k, lift) => linspace(0, 2 * Math.PI, 49).map(a => {
      const e = 0.28, x = Math.sign(Math.cos(a)) * Math.abs(Math.cos(a)) ** e, y = Math.sign(Math.sin(a)) * Math.abs(Math.sin(a)) ** e;
      return vAdd(vAdd(centre, vScale(n, lift)), vAdd(vScale(along, ds * k * x), vScale(up, dh * k * y)));
    });
    const rings = [ring(0.02, -back), ring(0.95, -back), ring(1, -back * 0.9), ring(1, thickness * 0.5), ring(0.985, thickness * 0.85), ring(0.95, thickness), ring(0.02, thickness)];
    emitWing(mesh, rings.map(r => ({ ring: r, te: r[0], le: r[24] })), { zone: ZONE.TRIM });
  };
  pad([2.1245, 1.0245, H], vScale(vNorm([0.28, 0.96, 0]), -1), vNorm([0.96, -0.28, 0]), 0.0150, 0.0120, 0.005, 0.0015);
}

// Small posts that hold the deck's lip over the rear fender inside the outlet (007 x 008; the front one from 007 alone).
function addOutletStruts(mesh) {
  for (const [s, w, chord, thick, yaw] of [[1.6275, 0.8650, 0.019, 0.0070, 0.20], [1.5520, 0.9562, 0.018, 0.0066, 0.30], [1.3560, 0.9720, 0.012, 0.0045, 0.20]]) {
    const low = panelHeight('fenderR', s, w), high = panelHeight('clam', s, w) - 0.0032;
    // the deck's skin has no underside of its own here: stop just below it
    const cs = Math.cos(yaw), sn = Math.sin(yaw);
    const stations = [[-0.004, 1.5], [0, 1.28], [0.0025, 1.08], [0.006, 1], [0.5, 1], [-0.006, 1], [-0.0025, 1.08], [0, 1.20]].map(([d, k], i) => {
      const h = i < 4 ? low + d : i === 4 ? (low + high) / 2 : high + d;
      const ring = linspace(0, 2 * Math.PI, 25).map(a => {
        const x = Math.cos(a) * chord / 2 * k, y = Math.sin(a) * thick / 2 * k;
        return [s + x * cs - y * sn, w + x * sn + y * cs, h];
      });
      return { ring, te: ring[0], le: ring[12] };
    });
    emitWing(mesh, stations, { zone: ZONE.CARBON, ao: 0.7, capStart: false, capEnd: false });
  }
}

function addTailWing(mesh) {
  addOutletStruts(mesh);
  addFoils(mesh);
  addBeam(mesh);
  addSupports(mesh);
  addStay(mesh);
}

export { addTailWing, lightBar, REAR_WING_PIVOT };
