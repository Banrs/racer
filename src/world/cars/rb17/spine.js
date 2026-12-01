// RB17 dorsal spine: the roof intake, the straight duct that tapers from it to the tailpipe, the fin along its
// crown, the louvres, the outlet gills beside it and the rounded-square tailpipe.
// The cover is lofted on a few straight rails measured in 004, 005, 008 and 013. Car frame [s, w, h], metres.
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, analyticSurface, emitSurface, emitTrimFlange } from './cad.js';

// ---- Rails ------------------------------------------------------------------------------------------
// Crown of the duct, where the fin stands: level over the intake, easing into one straight fall from s = .65 (004).
const crownLine = cubicPts([[.055, 1.0640], [.075, 1.0710], [.10, 1.0732], [.14, 1.0735], [.18, 1.0722], [.233, 1.0688], [.30, 1.0622], [.368, 1.0525],
  [.45, 1.0390], [.55, 1.0197], [.65, .9990], [.75, .9775], [.90, .9440], [1.05, .9102], [1.20, .8764], [1.35, .8426], [1.50, .8088], [1.60, .7863], [1.74, .7548]]);
const crownH = s => crownLine.eval(s);
// Where the duct's side turns out into the flank, and behind the collar the edge of the tail channel.
const creaseW = cubicPts([[-.10, .100], [.04, .103], [.07, .1135], [.124, .1328], [.20, .1518], [.31, .1655], [.43, .1668],
  [.54, .1660], [.66, .1628], [.88, .1535], [1.10, .1430], [1.34, .1310], [1.57, .1184], [1.66, .1130], [1.737, .1082],
  [1.8145, .1064], [1.95, .1055], [2.10, .1046], [2.232, .1040]]);
const creaseH = cubicPts([[-.10, .9850], [0, .9720], [.05, .9645], [.10, .9575], [.20, .9440], [.36, .9272], [.50, .9095], [.62, .8912], [.75, .8705], [1.0, .8298],
  [1.30, .7785], [1.50, .7430], [1.60, .7222], [1.66, .7080], [1.70, .6988], [1.737, .6892], [1.8145, .6700], [1.90, .6470], [2.05, .6068], [2.232, .5560]]);
// Outward run and height of the fillet at the foot. Beside the intake the side tucks under instead.
const flare = cubicPts([[.03, -.0110], [.07, -.0080], [.124, 0], [.20, .0095], [.31, .0135], [.50, .0115], [1.0, .0095],
  [1.57, .0080], [1.66, .0075], [1.737, .0062]]);
const footRise = cubicPts([[.03, .044], [.07, .040], [.124, .031], [.20, .023], [.31, .019], [.60, .019], [1.0, .019], [1.57, .016], [1.66, .014], [1.70, .011], [1.737, .006]]);
const fullness = cubicPts([[.04, 2.30], [.12, 2.38], [.30, 2.45], [.80, 2.35], [1.20, 2.20], [1.60, 2.05]]);
const wallW = s => creaseW.eval(s) - flare.eval(s);

// The shallow dish in the roof beside the intake's foot.
const dishDepth = (s, w) => .006 * sstep5(-.035, .040, s) * (1 - sstep5(.075, .150, s)) * (1 - sstep5(.130, .190, w));

// The flank of the cover between the crease and the outer edge: level beside the duct, rolling into the bodywork.
const creaseSlope = pchipPts([[0, 0], [.30, -.02], [.60, -.12], [1.0, -.14], [1.40, -.08], [1.60, -.02], [1.75, -.05], [1.85, .20], [2.0, .52], [2.10, .85], [2.232, .68]]);
const edgeSlope = pchipPts([[0, -1.60], [.10, -1.55], [.20, -1.45], [.30, -1.25], [.40, -1.10], [.50, -1.07], [.60, -1.00], [.70, -.92],
  [.80, -.88], [.90, -.88], [1.0, -.91], [1.10, -.94], [1.20, -.92], [1.30, -.87], [1.40, -.81], [1.50, -.78], [1.60, -.76],
  [1.70, -.73], [1.80, -.58], [1.90, -.30], [2.0, .02], [2.10, .35], [2.20, .50]]);
function flankHeight(s, w, edge) {
  const w0 = creaseW.eval(s), h0 = creaseH.eval(s), run = edge.w - w0;
  const t = clamp((w - w0) / run, 0, 1), t2 = t * t, t3 = t2 * t;
  return h0 * (2 * t3 - 3 * t2 + 1) + edge.h * (3 * t2 - 2 * t3)
    + run * (creaseSlope.eval(s) * (t3 - 2 * t2 + t) + edgeSlope.eval(s) * (t3 - t2));
}

// ---- Tailpipe and the channel behind it ---------------------------------------------------------------
const creaseEdge = s => creaseW.eval(s);
const PIPE = { centre: [1.671, 0, .7065], run: .0710, rise: .06325, breadth: .0815, power: 2.35 };
const pipeLength = Math.hypot(PIPE.run, PIPE.rise);
const pipeRadius = (s, w) => (Math.abs((s - PIPE.centre[0]) / PIPE.run) ** PIPE.power
  + Math.abs(w / PIPE.breadth) ** PIPE.power) ** (1 / PIPE.power);
const pipePlane = s => PIPE.centre[2] - (s - PIPE.centre[0]) * PIPE.rise / PIPE.run;
const sdfPipe = (s, w) => (pipeRadius(s, w) - 1.016) * PIPE.breadth;
const channelFloor = pchipPts([[1.50, .7100], [1.60, .6815], [1.70, .6530], [1.742, .6408], [1.80, .6230], [1.90, .5925], [2.03, .5540], [2.13, .5285],
  [2.19, .5172], [2.232, .5102]]);
const channelPower = pchipPts([[1.70, 2.7], [1.90, 2.5], [2.232, 1.75]]);
function tubHeight(s, w) {
  const y = clamp(w / creaseW.eval(s), 0, 1), floor = channelFloor.eval(s);
  return lerp(floor, creaseH.eval(s) - .0006 * (1 - sstep5(2.12, 2.215, s)), y ** channelPower.eval(s));   // the joint's step dies out before the lip
}
function coverHeight(s, w, edge) {
  const w0 = creaseW.eval(s);
  if (w >= w0) return flankHeight(s, w, edge);
  if (s <= 1.48) return creaseH.eval(s);
  return lerp(creaseH.eval(s), tubHeight(s, w), sstep5(1.48, 1.55, s));
}

// The outlet gills beside the collar: pockets that leave the skin at the front and ramp down aft to a wall (005, 008, 013).
const GILL0 = 1.425, GILL1 = 1.547;
const gillIn = pchipPts([[1.40, .1395], [1.425, .1385], [1.474, .1340], [1.508, .1310], [1.532, .1306], [1.541, .1318], [1.547, .1360]]);
const gillOuter = pchipPts([[1.40, .1795], [1.425, .1780], [1.4866, .1735], [1.520, .1707], [1.533, .1690], [1.542, .1650], [1.547, .1580]]);
const sdfGill = (s, w) => Math.max(GILL0 - s, s - GILL1, gillIn.eval(clamp(s, 1.40, GILL1)) - w, w - gillOuter.eval(clamp(s, 1.40, GILL1)));
function addGills(mesh, skin) {
  const point = (u, v) => {
    const s = lerp(GILL0, GILL1, u), w0 = gillIn.eval(s), w1 = gillOuter.eval(s), w = lerp(w0, w1, v);
    const wall = Math.min(sstep(0, .0030, w - w0), sstep(0, .0030, w1 - w), sstep(0, .0030, GILL1 - s));
    return [s, w, skin(s, w) - .0245 * u ** 1.35 * lerp(.72, 1, v) * wall];
  };
  const edge = (d, n) => linspace(0, d, n);
  const across = [...edge(.10, 6), ...linspace(.10, .90, 9).slice(1), ...edge(.10, 6).slice(1).map(x => .90 + x)];
  emitSurface(mesh, patch(point), [...linspace(0, .94, 24), ...linspace(.94, 1, 9).slice(1)], across, { zone: ZONE.CARBON, ao: (u, v) => lerp(.96, .42, u ** 1.5) });
}

// ---- Duct -----------------------------------------------------------------------------------------------
const ARCH = .78;          // share of the section's parameter on the crowned part, above the foot fillet
function ductSection(s, t) {
  const a = wallW(s), foot = creaseH.eval(s) - 1.0 * dishDepth(s, creaseW.eval(s)) - .0040 * (1 - sstep5(.10, .22, s));
  const side = foot + footRise.eval(s);
  if (t <= ARCH) {
    const angle = t / ARCH * Math.PI / 2, sn = Math.sin(angle), c = Math.cos(angle), n = fullness.eval(s);
    const r = (Math.abs(sn) ** n + Math.abs(c) ** n) ** (-1 / n);
    return [s, a * sn * r, side + (crownH(s) - side) * c * r];
  }
  const q = Math.min(1, (t - ARCH) / (1 - ARCH)), p = 1 - q;
  return [s, a * (1 - q * q) + creaseW.eval(s) * q * q, side * p * p + foot * (1 - p * p) - 2 * p * q * creaseSlope.eval(s) * Math.max(0, flare.eval(s))];
}
// Height of the plain skin over a plan point on its crowned part.
function ductHeight(s, w) {
  const n = fullness.eval(s), side = creaseH.eval(s) + footRise.eval(s);
  return side + (crownH(s) - side) * Math.max(0, 1 - Math.abs(w / wallW(s)) ** n) ** (1 / n);
}
// The collar: the cut edge of the cover over the tailpipe, and its legs down to the channel's shoulders.
const collarPts = [[1.5785, 0, .7857], [1.5788, .0150, .7846], [1.5793, .0312, .7812], [1.5832, .0508, .7745], [1.5942, .0708, .7638], [1.6128, .0880, .7448],
  [1.6380, .0967, .7305], [1.6691, .1035, .7135], [1.7093, .1072, .6978], [1.737, .1082, .6892]];
const collarAt = (() => {
  const d = [0];
  for (let i = 1; i < collarPts.length; i++) d.push(d[i - 1] + vLen(vSub(collarPts[i], collarPts[i - 1])));
  const [s, w, h] = [0, 1, 2].map(k => pchipPts(collarPts.map((p, i) => [d[i] / d.at(-1), p[k]])));
  return q => [s.eval(q), w.eval(q), h.eval(q)];
})();
// For each section parameter, the place on the collar where that line of the duct ends.
const collarRows = linspace(0, 1, 121).map(t => {
  let lo = 0, hi = 1;
  for (let i = 0; i < 40; i++) {
    const q = (lo + hi) / 2, p = collarAt(q);
    if (p[1] < ductSection(p[0], t)[1]) lo = q; else hi = q;
  }
  const p = collarAt((lo + hi) / 2);
  return [t, p[0], p[2] - ductSection(p[0], t)[2]];
});
const collarS = pchipPts(collarRows.map(([t, s]) => [t, s]));
const collarDrop = pchipPts(collarRows.map(([t, , d]) => [t, d]));
const mouthS = pchipPts([[0, .069], [.25, .065], [.45, .056], [.62, .045], [.78, .038], [.90, .038], [1, .043]]);
function ductPoint(u, t) {
  const v = clamp(t, 0, 1), end = collarS.eval(v), s = lerp(mouthS.eval(v), end, u), p = ductSection(s, v);
  p[2] += collarDrop.eval(v) * Math.max(0, 1 - (end - s) / .060) ** 2;
  return p;
}
// Frames on a patch that is only defined over u, v in [0, 1]; symmetric across v = 0 when `even`.
const patch = (fn, even = false, du = 2e-4, dv = 2e-4) => ({
  frame(u, v) {
    const u0 = Math.max(0, u - du), u1 = Math.min(1, u + du), v0 = Math.max(0, v - dv), v1 = Math.min(1, v + dv);
    const su = vScale(vSub(fn(u1, v), fn(u0, v)), 1 / (u1 - u0));
    const sv = even && v < 1e-6 ? [0, 1, 0] : vScale(vSub(fn(u, v1), fn(u, v0)), 1 / (v1 - v0));
    return { p: fn(u, v), su, sv, n: vNorm(vCross(su, sv)) };
  },
});
const DUCT = patch(ductPoint, true);

// A rolled, returned edge along a row of frames { p, n, t }: round by `r` towards `out`, down by `depth`, back under by `under`.
function rolledEdge(mesh, rows, { r, depth, under, aoEnd = .35 }) {
  const first = mesh.vertexCount, indices = mesh.i.length;
  const profile = [...linspace(0, Math.PI / 2, 5).map(a => [r * Math.sin(a), -r * (1 - Math.cos(a)), Math.sin(a), Math.cos(a), 1]),
    [r, -depth + r, 1, 0, .8], ...linspace(0, Math.PI / 2, 4).slice(1).map(a => [r * Math.cos(a), -depth + r - r * Math.sin(a), Math.cos(a), -Math.sin(a), .6]),
    [-under, -depth, 0, -1, aoEnd]];
  const grid = rows.map(({ p, n, out, size = 1 }) => profile.map(([x, y, nx, ny, ao]) => mesh.v(
    vAdd(p, vAdd(vScale(out, x * size), vScale(n, y * size))), vNorm(vAdd(vScale(out, nx), vScale(n, ny))), ZONE.CARBON, ao)));
  const facing = vDot(vCross(vSub(rows[1].p, rows[0].p), rows[0].out), rows[0].n) > 0;
  for (let i = 1; i < grid.length; i++) for (let k = 1; k < profile.length; k++) {
    const [a, b, c, d] = [grid[i - 1][k - 1], grid[i][k - 1], grid[i][k], grid[i - 1][k]];
    if (facing) mesh.quad(a, b, c, d); else mesh.quad(a, d, c, b);
  }
  mesh.mirrorRange(first, indices);
}

// ---- Louvres ----------------------------------------------------------------------------------------
// Four gills each side of the fin. Each opens aft under the rolled edge ahead of it and ramps back up to the skin;
// the edges run out from the fin and turn aft along the pocket's outer side.
const GILL_S = [.1811, .2392, .2984, .3576, .4168], GILL_IN = .0155, GILL_DEPTH = .0105;
const gillOut = s => .1075 + .0325 * (s - .23);
const gillShape = pchipPts([[-.10, .030], [0, .0130], [.025, .0055], [.06, .0015], [.11, 0], [.20, .0012], [.37, .0062], [.63, .0150], [.82, .0250],
  [.93, .0390], [.975, .0540], [1, .0760], [1.10, .16]]);
const gillEdge = (i, w) => i === 4 ? .4400 : GILL_S[i] + gillShape.eval((w - GILL_IN) / (gillOut(GILL_S[i] + .07) - GILL_IN));
const louvreTrim = (s, w) => Math.max(gillEdge(0, w) - s, s - gillEdge(4, w), GILL_IN - w, w - gillOut(s));
function addLouvres(mesh) {
  for (let i = 0; i < 4; i++) {
    const point = (u, v) => {
      const q = lerp(-.17, 1, u);
      let s = GILL_S[i] + .03, w = 0;
      for (let k = 0; k < 6; k++) {
        w = lerp(GILL_IN - .0008, gillOut(s) + .0008, v);
        s = lerp(gillEdge(i, w), gillEdge(i + 1, w), q);
      }
      const walls = sstep(0, .0036, w - GILL_IN) * sstep(0, .0036, gillOut(s) - w);
      return [s, w, ductHeight(s, w) - GILL_DEPTH * (1 - Math.max(0, q)) ** 1.25 * walls];
    };
    emitSurface(mesh, patch(point), linspace(0, 1, 13), [...linspace(0, .045, 5), ...linspace(.045, .70, 14).slice(1), ...linspace(.70, 1, 14).slice(1)],
      { zone: ZONE.CARBON, ao: u => lerp(.12, .98, sstep5(.10, .60, u)) });
    const outer = gillOut(GILL_S[i] + .07), row = linspace(GILL_IN, outer, 44).map(w => {
      const s = gillEdge(i, w), e = 1e-4;
      const p = [s, w, ductHeight(s, w)];
      const n = vNorm([-(ductHeight(s + e, w) - ductHeight(s - e, w)) / (2 * e), -(ductHeight(s, w + e) - ductHeight(s, w - e)) / (2 * e), 1]);
      const a = Math.max(GILL_IN, w - 3e-4), b = Math.min(outer, w + 3e-4), along = vNorm([gillEdge(i, b) - gillEdge(i, a), b - a, ductHeight(gillEdge(i, b), b) - ductHeight(gillEdge(i, a), a)]);
      return { p, n, out: vNorm(vCross(along, n)) };
    });
    if (row[20].out[0] < 0) row.forEach(f => { f.out = vScale(f.out, -1); });
    rolledEdge(mesh, row, { r: .0012, depth: .0038, under: .009, aoEnd: .15 });
  }
}

function addDuct(mesh) {
  const us = [...linspace(0, .05, 9), ...linspace(.05, .27, 60).slice(1), ...linspace(.27, .94, 34).slice(1), ...linspace(.94, 1, 14).slice(1)];
  const vs = [...linspace(0, ARCH * .55, 18), ...linspace(ARCH * .55, ARCH, 15).slice(1), ...linspace(ARCH, 1, 11).slice(1)];
  emitSurface(mesh, DUCT, us, vs, { trim: (u, v, p) => (v < ARCH ? louvreTrim(p[0], p[1]) : 1), zone: ZONE.CARBON,
    ao: (u, v) => lerp(.98, .86, sstep5(.75, 1, v)) });
  const rows = linspace(0, 1, 90).map(t => {
    const f = DUCT.frame(1, t), a = ductPoint(1, Math.max(0, t - .004)), b = ductPoint(1, Math.min(1, t + .004));
    const along = t < 1e-6 ? [0, 1, 0] : vNorm(vSub(b, a));
    return { p: f.p, n: f.n, out: vNorm(vCross(along, f.n)), size: lerp(1, .10, sstep5(.52, .95, t)) };
  });
  rolledEdge(mesh, rows, { r: .0018, depth: .010, under: .004 });
  addLouvres(mesh);
  addIntake(mesh, vs);
}

// ---- Intake -----------------------------------------------------------------------------------------
const MOUTH = { h: 1.0200, rise: .0410, breadth: .1092, turn: 2.18 };
function addIntake(mesh, rows, roofHeight = intakeRoof) {
  const foot = ductPoint(0, 1), curves = new Map();
  function contour(angle) {
    if (curves.has(angle)) return curves.get(angle);
    const a = clamp(angle, 0, Math.PI), upper = a <= MOUTH.turn, t = upper ? a / MOUTH.turn : Math.sin(a) / Math.sin(MOUTH.turn);
    const s = upper ? 0 : lerp(.004, foot[0], t * t), w = foot[1] * t;
    const outer = upper ? ductPoint(0, t) : [s, w, lerp(roofHeight(s, w) + .0003, foot[2], t ** 6)];
    const height = MOUTH.h + MOUTH.rise * Math.cos(a), lip = [.0138 + .54 * (height - .979), MOUTH.breadth * Math.sin(a), height];
    const chord = vLen(vSub(lip, outer));
    let first = vLerp(outer, lip, .36);
    if (upper) first = vLerp(vAdd(outer, vScale(vNorm(vSub(outer, ductPoint(.002, t))), chord * .45)), first, sstep5(.88, 1, t));
    const curve = { outer, first, lip };
    curves.set(angle, curve);
    return curve;
  }
  const face = analyticSurface((u, a) => {
    const { outer, first, lip } = contour(a), k = clamp(u, 0, 1), last = [lip[0] - .004, lip[1], lip[2]];
    const left = vLerp(outer, first, k), middle = vLerp(first, last, k), right = vLerp(last, lip, k);
    return vLerp(vLerp(left, middle, k), vLerp(middle, right, k), k);
  }, 3e-4, 2e-4);
  const arc = [...rows.map(t => t * MOUTH.turn), ...linspace(MOUTH.turn, Math.PI, 24).slice(1)];
  emitSurface(mesh, face, linspace(0, 1, 13), arc, { flip: true, zone: ZONE.CARBON });
  const inside = analyticSurface((d, a) => {
    const { lip } = contour(a), fade = sstep5(0, .19, d);
    return [lip[0] + d, lip[1] * (1 - .16 * fade), lerp(lip[2], MOUTH.h, .30 * fade) - .007 * fade];
  }, 2e-4, 2e-4);
  emitSurface(mesh, inside, linspace(0, .19, 12), arc, { flip: true, zone: ZONE.CARBON, ao: d => lerp(.72, .12, sstep5(0, .15, d)) });
  const first = mesh.vertexCount, indices = mesh.i.length, normal = [-1, 0, 0];
  const centre = mesh.v([.19, 0, MOUTH.h - .007], normal, ZONE.TRIM, .09);
  const rim = arc.map(a => mesh.v(inside.frame(.19, a).p, normal, ZONE.TRIM, .09));
  for (let i = 1; i < rim.length; i++) mesh.tri(centre, rim[i - 1], rim[i]);
  mesh.mirrorRange(first, indices);
}
let intakeRoof = () => 0;

// ---- Fin --------------------------------------------------------------------------------------------
const finTop = pchipPts([[.146, 1.0738], [.183, 1.0770], [.36, 1.0855], [.5365, 1.0923], [.713, 1.0990], [.89, 1.1038], [1.00, 1.1044], [1.067, 1.1040],
  [1.12, 1.1030], [1.155, 1.1010], [1.187, 1.0970], [1.217, 1.0905], [1.261, 1.0715], [1.305, 1.0414], [1.3495, 1.0007], [1.420, .9334],
  [1.491, .8643], [1.5525, .8040], [1.562, .7985]]);
function addFin(mesh) {
  const S0 = .146, S1 = 1.562, half = .0024, tip = .0022, root = .0065;
  const point = (u, v) => {
    const s = lerp(S0, S1, u), base = ductPoint((s - mouthS.eval(0)) / (collarS.eval(0) - mouthS.eval(0)), 0)[2] - .0006;
    const rise = Math.max(.0006, finTop.eval(s) - base), ends = Math.sqrt(clamp((s - S0) / .030, 0, 1) * clamp(2 - (s - S0) / .030, 0, 1)) || 0;
    const nose = s - S0 < .030 ? ends : 1, tailGap = (S1 - s) / .011, tail = tailGap < 1 ? Math.sqrt(Math.max(0, 1 - (1 - tailGap) ** 2)) : 1;
    const k = nose * tail, r = Math.min(root, rise * .45), cap = Math.min(tip, rise * .25), t = half * k;
    if (v < .30) { const a = v / .30 * Math.PI / 2; return [s, t + root * k * (1 - Math.sin(a)), base + r * (1 - Math.cos(a))]; }
    if (v < .75) return [s, t, lerp(base + r, base + rise - cap, (v - .30) / .45)];
    const a = (v - .75) / .25 * Math.PI / 2;
    return [s, t * Math.cos(a), base + rise - cap + cap * Math.sin(a)];
  };
  const us = [...linspace(0, .022, 8), ...linspace(.022, .64, 22).slice(1), ...linspace(.64, .82, 22).slice(1), ...linspace(.82, .985, 14).slice(1), ...linspace(0, 1, 13).slice(1).map(x => 1 - .015 * (1 - x) ** 2)];
  const vs = [...linspace(0, .30, 7), ...linspace(.30, .75, 4).slice(1), ...linspace(.75, 1, 5).slice(1)];
  emitSurface(mesh, patch(point), us, vs, { zone: ZONE.CARBON, ao: (u, v) => lerp(.82, .98, sstep5(0, .35, v)) });
}

// ---- Tailpipe ---------------------------------------------------------------------------------------
const pipeUp = vNorm([-PIPE.run, 0, PIPE.rise]), pipeAxis = vNorm([PIPE.rise, 0, PIPE.run]);
const onPipe = (u, w, d) => [PIPE.centre[0] + pipeUp[0] * u + pipeAxis[0] * d, w, PIPE.centre[2] + pipeUp[2] * u + pipeAxis[2] * d];
const rimAt = a => {
  const c = Math.cos(a), s = Math.max(0, Math.sin(a)), p = 2 / PIPE.power;
  return [pipeLength * Math.sign(c) * Math.abs(c) ** p, PIPE.breadth * s ** p];
};
// The casing the ring sits on: a seat that falls away under the lip and ends in a rolled edge over the channel.
function addSeat(mesh) {
  const surf = patch((u, v) => {
    const [x, w] = rimAt(v * Math.PI), k = lerp(1.004, 1.62, u);
    return onPipe(x * k, w * k, -.0095 - .085 * (k - 1) - .004 * sstep5(1.0, 1.10, k));
  }, true);
  const trim = (u, v, [s, w]) => Math.max(-9, Math.min(1.715 - s, -((s - 1.702) * .0155 + (w - .0775) * .085) / .0864));
  const { loops } = emitSurface(mesh, surf, linspace(0, 1, 20), linspace(0, .72, 60), { trim, flip: surf.frame(.3, .2).n[2] < 0, zone: ZONE.CARBON,
    ao: (u, v) => lerp(.80, .30, sstep5(.10, .5, u)) });
  for (const loop of loops) emitTrimFlange(mesh, surf, loop, { flip: surf.frame(.3, .2).n[2] < 0, rollR: .0015, depth: .005, rollSegs: 4, depthSegs: 1, zone: ZONE.CARBON, aoEnd: .4 });
}

// The ring's thin lip, and the pipe running level forward from it: seen along the ring's axis its floor is a ramp.
function addTailpipe(mesh) {
  // Each ring: share of the rim's breadth, its lowest point and depth under the ring plane, zone, occlusion.
  const L = pipeLength, M = ZONE.METAL, C = ZONE.CHROME;
  const band = (rows, steps) => {
    const n = rows.length - 1, rail = [0, 1, 2, 4].map(k => (steps > 1 ? cubicPts : pchipPts)(rows.map((r, i) => [i / n, r[k]])));
    emitSurface(mesh, patch((u, v) => {
      const [x, w] = rimAt(v * Math.PI), [breadth, low, depth] = rail.map(c => c.eval(u));
      return onPipe(lerp(low, L * Math.max(breadth, .93), (x / L + 1) / 2), w * breadth, -depth);
    }, true), linspace(0, 1, n * steps + 1), linspace(0, 1, 65), { zone: u => rows[Math.min(n, Math.floor(u * n + 1e-6))][3], ao: u => rail[3].eval(u) });
  };
  band([[1.012, -L * 1.012, .0165, M, .35], [1.011, -L * 1.011, .0060, M, .7], [1.008, -L * 1.008, .0016, C, .9], [1, -L, 0, C, 1],
    [.990, -L * .990, .0006, C, 1], [.980, -L * .980, .0026, M, .95], [.972, -L * .972, .0060, M, .9]], 1);
  band([[.972, -L * .972, .0060, M, .92], [.968, -L * .93, .0078, M, .92], [.962, -L * .74, .0110, M, .92], [.950, -L * .46, .0165, M, .90],
    [.925, -L * .14, .0260, M, .84], [.890, L * .14, .0400, M, .66], [.860, L * .34, .0620, M, .40], [.840, L * .46, .0900, M, .18], [.830, L * .54, .1300, M, .06]], 4);
  const first = mesh.vertexCount, indices = mesh.i.length;
  const deep = (x, w) => mesh.v(onPipe(lerp(L * .54, L * .93, (x / L + 1) / 2), w * .83, -.1300), pipeAxis, ZONE.TRIM, .04);
  const centre = deep(0, 0), rim = linspace(0, Math.PI, 41).map(a => deep(...rimAt(a)));
  for (let i = 1; i < rim.length; i++) mesh.tri(centre, rim[i - 1], rim[i]);
  // The splitter: an upright plate from the ring's top down to the pipe's floor, its edge bright and rounded.
  const edge = k => onPipe(L * lerp(.965, -.30, k), 0, -.0035 - .009 * k - .020 * k ** 8);
  const half = .0013, profile = [[.12, half, 0, 1, .12], [.04, half, 0, 1, .6], [.0013, half, 0, 1, .85], [.0004, half * .72, .7, .7, 1], [0, 0, 1, 0, 1]];
  const grid = linspace(0, 1, 25).map(k => { const p = edge(k); return profile.map(([d, w, ns, nw, ao], i) => mesh.v(vAdd(p, vScale(pipeAxis, -d)).map((x, a) => (a === 1 ? w : x)), vNorm(vAdd(vScale(pipeAxis, ns), [0, nw, 0])), i > 1 ? C : M, ao)); });
  for (let i = 1; i < grid.length; i++) for (let j = 1; j < profile.length; j++) mesh.quad(grid[i - 1][j - 1], grid[i][j - 1], grid[i][j], grid[i - 1][j]);
  mesh.mirrorRange(first, indices);
}

// Dark strip behind the open joints beside the channel, so no daylight shows through them.
function addJointBacking(mesh) {
  const strip = patch((u, v) => {
    const s = lerp(1.725, 2.2290, u), w = creaseW.eval(s) + lerp(-.0060, .0060, v);
    const w0 = creaseW.eval(s), skin = w < w0 ? tubHeight(s, w) : creaseH.eval(s) + (w - w0) * Math.max(0, creaseSlope.eval(s));
    return [s, w, skin - .0030];
  });
  emitSurface(mesh, strip, linspace(0, 1, 40), [0, .25, .5, .75, 1], { zone: ZONE.TRIM, ao: .2 });
}

function addSpine(mesh, roof) {
  intakeRoof = roof;
  addGills(mesh, roof);
  addDuct(mesh);
  addFin(mesh);
  addSeat(mesh);
  addJointBacking(mesh);
  addTailpipe(mesh);
}

export { dishDepth, flankHeight, creaseEdge, sdfPipe, coverHeight, sdfGill, addSpine };
