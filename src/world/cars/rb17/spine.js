// RB17 dorsal spine: the roof intake, the straight duct that tapers from it to the tailpipe, the fin along its
// crown, the louvres, the outlet gills beside it and the rounded-square tailpipe.
// The cover is lofted on a few straight rails measured in 004, 005, 008 and 013. Car frame [s, w, h], metres.
import { shoulder, onShoulder } from './shoulder.js';
import { greenhouseEdge } from './package.js';
import { ZONE } from '../../carslot.js';
import { clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, emitRows, emitSurface } from './cad.js';

// ---- Rails ------------------------------------------------------------------------------------------
// Crown of the duct, where the fin stands: level over the intake, easing into one straight fall from s = .65 (004).
const crownLine = cubicPts([[.055, 1.0640], [.075, 1.0710], [.10, 1.0732], [.14, 1.0735], [.18, 1.0722], [.233, 1.0688], [.30, 1.0622], [.368, 1.0525],
  [.45, 1.0390], [.55, 1.0197], [.65, .9990], [.75, .9775], [.90, .9440], [1.05, .9102], [1.20, .8764], [1.35, .8426], [1.455, .8187], [1.52, .8030], [1.58, .7868], [1.67, .7610], [1.74, .7410]]);
const crownH = s => crownLine.eval(s);
// Where the duct's side turns out into the flank, and behind the collar the edge of the tail channel.
const creaseW = cubicPts([[.025, .1190], [.085, .1484], [.137, .1610], [.20, .1692], [.31, .1716], [.43, .1670],
  [.54, .1660], [.66, .1628], [.88, .1535], [1.10, .1430], [1.34, .1310], [1.57, .1184], [1.66, .1130], [1.737, .1082],
  [1.8145, .1064], [1.95, .1055], [2.10, .1046], [2.232, .1696 * 44 / 72]]);
const creaseH = cubicPts([[-.10, .9850], [0, .9720], [.05, .9645], [.10, .9575], [.20, .9440], [.36, .9272], [.50, .9095], [.62, .8912], [.75, .8705], [1.0, .8298],
  [1.30, .7785], [1.50, .7430], [1.60, .7222], [1.66, .7080], [1.70, .6988], [1.737, .6892], [1.8145, .6700], [1.90, .6470], [2.05, .6068], [2.232, .5560]]);
// The top turns downward into a nearly upright wall. Its knee is well above
// the foot at the airbox. Aft it falls almost straight to the exhaust bezel.
const wall = cubicPts([[.12, .1280], [.137, .1318], [.20, .1408], [.31, .1500], [.44, .1546],
  [.54, .1558], [.68, .1535], [.90, .1433], [1.17, .1300], [1.39, .1192], [1.57, .1105], [1.68, .1047], [1.737, .1020]]);
const knee = cubicPts([[.12, 1.0000], [.137, .9970], [.20, .9825], [.31, .9587], [.44, .9371], [.60, .9106], [.85, .8710],
  [1.15, .8214], [1.32, .7924], [1.45, .7684], [1.57, .7416], [1.66, .7171], [1.737, .6942]]);
const fullness = cubicPts([[.12, 2.33], [.30, 2.53], [.55, 2.47], [.80, 2.32], [1.10, 2.20], [1.38, 2.10], [1.61, 2.02], [1.737, 2.00]]);

// The flank of the cover between the crease and the outer edge: level beside the duct, rolling into the bodywork.
const creaseSlope = cubicPts([[0, 0], [.30, -.02], [.60, -.12], [1.0, -.14], [1.40, -.08], [1.60, -.02], [1.75, -.05], [1.85, .20], [2.0, .52], [2.10, .85], [2.232, .68]]);
const edgeSlope = cubicPts([[0, -1.60], [.10, -1.55], [.20, -1.45], [.30, -1.25], [.40, -1.10], [.50, -1.07], [.60, -1.00], [.70, -.92],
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
const PIPE = { centre: [1.671, 0, .7065], run: .0711, rise: .0637, breadth: .0815, power: 2.415 };
const pipeLength = Math.hypot(PIPE.run, PIPE.rise);
const pipeRadius = (s, w) => (Math.abs((s - PIPE.centre[0]) / PIPE.run) ** PIPE.power
  + Math.abs(w / PIPE.breadth) ** PIPE.power) ** (1 / PIPE.power);
// Continue the cut forward along the duct so the hot pipe passes through the
// deck. The front of a simple oval trim would slice across the gas passage.
const sdfPipe = (s, w) => s < PIPE.centre[0]
  ? Math.max(1.48 - s, Math.abs(w) - .974 * PIPE.breadth)
  : (pipeRadius(s, w) - .974) * PIPE.breadth;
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

// The two scoops beside the pipe have a swept, round-cornered exit. The
// sloping tongue leaves a widening passage down the outside and across the
// rear (005), while the inside edge is rolled back into the cover (013).
const GILL0 = 1.441;
const gillIn = s => .1362 - .091 * (s - 1.45);
const gillOuter = s => .1760 - .078 * (s - 1.45);
const gillEnd = pchipPts([[0, 1.5360], [.009, 1.5420], [.03, 1.5480], [.07, 1.5520], [.145, 1.5540],
  [.21, 1.5540], [.40, 1.5520], [.64, 1.5475], [.79, 1.5422], [.90, 1.5374], [.97, 1.5320], [1, 1.5235]]);
function sdfGill(s, w) {
  if (s < 1.385 || s > 1.620) return .055;
  const a = gillIn(s), b = gillOuter(s), t = clamp((w - a) / (b - a), 0, 1);
  return Math.max(GILL0 - s, s - gillEnd.eval(t), a - w, w - b);
}
function addGills(mesh, skin) {
  const samples = [...linspace(0, .94, 12), ...linspace(.94, 1, 7).slice(1)];
  const widths = [...linspace(0, .105, 8), ...linspace(.105, .90, 8).slice(1), ...linspace(.90, 1, 7).slice(1)];
  const bay = patch((u, v) => {
    const s = lerp(GILL0 - .002, gillEnd.eval(v) + .002, u), w = lerp(gillIn(s) - .0012, gillOuter(s) + .0012, v);
    const sides = sstep(0, .075, v) * sstep(0, .075, 1 - v) * sstep(0, .065, 1 - u);
    return [s, w, skin(s, w) - .003 - .031 * u ** 1.4 * sides];
  });
  const recess = [...linspace(0, .86, 10), .904, .928, .935, .938, .944, .956, .976, .988, .995, .998, 1];
  const wall = [0, .002, .008, .019, .039, .058, .069, .073, .075, .087, .119, .163, .216];
  const edges = [...wall, ...linspace(.24, .76, 7), ...wall.map(t => 1 - t).reverse()];
  emitSurface(mesh, bay, recess, edges, { zone: ZONE.CARBON, ao: .18 });
  const tongue = (u, v, drop = 0) => {
    const s = lerp(GILL0, 1.5375 - .0085 * v * v - .0075 * (1 - sstep(0, .12, v)), u);
    const w = lerp(gillIn(s), gillOuter(s) - .0118 * u ** 1.6, v);
    const depth = .021 * u * u * (1.5 - .5 * u) * (1 - .14 * v) * sstep(0, .105, v);
    return [s, w, skin(s, w) - depth - drop * .0017];
  };
  emitSurface(mesh, patch(tongue), samples, widths, { zone: ZONE.CARBON, ao: u => lerp(.93, .47, u ** 1.5) });
  emitSurface(mesh, patch((u, v) => tongue(u, v, 1)), samples, widths, { flip: true, zone: ZONE.CARBON, ao: .14 });
  emitSurface(mesh, patch((u, v) => tongue(u, 1, v)), samples, [0, 1], { zone: ZONE.CARBON, ao: .32 });
  emitSurface(mesh, patch((u, v) => tongue(1, v, u)), [0, 1], widths, { zone: ZONE.CARBON, ao: .31 });
}

// ---- Duct -----------------------------------------------------------------------------------------------
// The boot is removable. The parting plane at station 137 mm crosses the
// arch and continues onto the roof, just ahead of the first pair of vanes.
const INLET = .136, DUCT_START = .138, DUCT_END = 1.737, ARCH = .78;
const VENT_END = .515, ventSpans = [5, 7, 7, 7, 7, 5];
const ventSteps = ventSpans.reduce((sum, n) => sum + n, 0);
const ductStations = [...linspace(DUCT_START, VENT_END, ventSteps + 1), ...linspace(VENT_END, .83, 16).slice(1), ...linspace(.83, 1.34, 17).slice(1),
  ...linspace(1.34, 1.42, 6).slice(1), ...linspace(1.42, 1.56, 24).slice(1), ...linspace(1.56, DUCT_END, 16).slice(1)];

// Take the section and the outboard tangent from the actual skin.
// Include each mating station so the two edges have matching vertices.
function seatRails(roof) {
  const stations = [.13, INLET, ...ductStations.filter(s => s < .65)], e = .0002;
  const height = cubicPts(stations.map(s => [s, roof(s, creaseEdge(s))]));
  const slope = cubicPts(stations.map(s => [s, (roof(s, creaseEdge(s) + e) - height.eval(s)) / e]));
  return { height, slope };
}

function ductSection(s, t, rails) {
  const a = wall.eval(s), side = knee.eval(s);
  if (t <= ARCH) {
    const angle = t / ARCH * Math.PI / 2, sn = Math.sin(angle), c = Math.cos(angle), n = fullness.eval(s);
    const r = (Math.abs(sn) ** n + Math.abs(c) ** n) ** (-1 / n);
    return [s, a * sn * r, side + (crownH(s) - side) * c * r];
  }
  const edge = creaseEdge(s), y = creaseH.eval(s);
  const join = !rails || s >= .64, e = .0002;
  const breadth = join && onShoulder(s) ? greenhouseEdge(s).w : 0;
  const base = breadth ? shoulder(s, edge / breadth) : [s, edge, join ? y : rails.height.eval(s)];
  const b = base[1], foot = base[2];
  const next = breadth && shoulder(s, (edge + e) / breadth);
  const slope = breadth ? (next[2] - foot) / (next[1] - b) : join ? creaseSlope.eval(s) : rails.slope.eval(s);
  const q = clamp((t - ARCH) / (1 - ARCH), 0, 1), p = 1 - q;
  // Quartic return. Pull the upright back inside the mouth, then roll
  // outwards onto the roof with exactly the local tangent at the landing.
  const run = b - a, tuck = .0027 * (1 - sstep5(.125, .26, s));
  const w = a - 6 * p * p * q * q * tuck + q ** 3 * (q + 1.2 * p) * run;
  // At the airbox entrance, match the quadratic term of w to bring
  // transverse curvature to zero. Fade that condition out downstream.
  const ease = q ** 4 * (1 - sstep5(INLET, .33, s));
  const lift = (side - foot) * (.8 + .2 * p) - ease * (.8 * (side - foot) + (6 * run + 6 * tuck) * slope);
  const h = foot + p * p * lift - 2.8 * p * q ** 3 * run * slope;
  return [s, w, h];
}
function ductHeight(s, w) {
  const n = fullness.eval(s), side = knee.eval(s);
  return side + (crownH(s) - side) * Math.max(0, 1 - Math.abs(w / wall.eval(s)) ** n) ** (1 / n);
}

// Cut the collar out of the same fair surface. The ends sweep back down to
// the two shoulders. No local draw-down of the skin beside the tailpipe.
const collarS = cubicPts([[0, 1.5785], [.12, 1.5790], [.21, 1.5817], [.30, 1.5885], [.39, 1.5990], [.47, 1.6120],
  [.55, 1.6300], [.63, 1.6497], [.72, 1.6700], [.80, 1.6852], [.89, 1.7038], [.96, 1.7230], [1, DUCT_END]], 0, .38);
function ductPoint(u, t, rails) {
  const station = lerp(DUCT_START, DUCT_END, u);
  if (station < VENT_END) return ductSection(station, t, rails);
  const q = (station - VENT_END) / (DUCT_END - VENT_END);
  return ductSection(lerp(VENT_END, collarS.eval(t), q), t, rails);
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


// A rolled, returned edge along a row of frames { p, n, t }: round by `r` towards `out`, down by `depth`, back under by `under`.
function rolledEdge(mesh, rows, { r, depth, under, aoEnd = .35 }) {
  const first = mesh.vertexCount, indices = mesh.i.length;
  const profile = [...linspace(0, Math.PI / 2, 5).map(a => [r * Math.sin(a), -r * (1 - Math.cos(a)), Math.sin(a), Math.cos(a), 1]),
    [r, -depth + r, 1, 0, .8], ...linspace(0, Math.PI / 2, 4).slice(1).map(a => [r * Math.cos(a), -depth + r - r * Math.sin(a), Math.cos(a), -Math.sin(a), .6]),
    ...(under ? [[-under, -depth, 0, -1, aoEnd]] : [])];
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
const GILL_S = [.1811, .2392, .2984, .3576, .421], GILL_IN = .0125;
const bladeDepth = [.0104, .0084, .0081, .00765];
const gillOut = s => .1106 + .0338 * (s - .23);
const gillShape = pchipPts([[0, .013], [.009, .0080], [.025, .0040], [.063, .0010], [.11, 0], [.20, .0012],
  [.37, .0062], [.63, .0150], [.82, .0250], [.93, .0390], [.975, .0520], [1, .0680]]);
const edgeStation = (i, t) => i < 0 ? DUCT_START : i > 4 ? VENT_END : GILL_S[i] + gillShape.eval(t);
const ventWidth = (s, t) => lerp(GILL_IN, gillOut(s), t);
const ventRows = [...linspace(0, .065, 6), ...linspace(.065, .83, 10).slice(1),
  ...linspace(.83, .955, 4).slice(1), ...linspace(.955, 1, 6).slice(1)];
const ventSide = .64 * ARCH;
const archWidth = s => ductSection(s, ventSide)[1];
function ventSection(s) {
  const n = fullness.eval(s);
  const angleAt = w => {
    const sn = w / wall.eval(s), c = (1 - sn ** n) ** (1 / n);
    return ARCH * Math.atan2(sn, c) / (Math.PI * .5);
  };
  const widths = [...linspace(0, GILL_IN, 3), ...ventRows.slice(1).map(t => ventWidth(s, t)),
    ...linspace(gillOut(s), archWidth(s), 4).slice(1)];
  return widths.map(angleAt);
}

// Use one set of boundary samples for the crown, the blade tips and the rails
// to either side. The underside of each blade passes under the previous lip.
// Both ends wash out onto the surface, so the slot has no upright end plates.
function addLouvres(mesh) {
  const tip = t => sstep5(0, .064, t) * sstep5(0, .107, 1 - t);
  let start = 0;
  for (let i = -1; i < 5; i++) {
    const count = ventSpans[i + 1], samples = linspace(0, 1, count + 1);
    const blade = i >= 0 && i < 4, tail = i === 3;
    const point = (u, t) => {
      const j = tip(t), q = blade ? u - .145 * (1 - u) * j : u;
      const s = lerp(edgeStation(i, t), edgeStation(i + 1, t), q), w = ventWidth(s, t);
      const drop = blade ? bladeDepth[i] * j * (1 - q) ** (tail ? 2.25 : 1.54) : 0;
      return [s, w, ductHeight(s, w) - drop];
    };
    const panel = patch(point);
    emitSurface(mesh, panel, samples, ventRows, { zone: ZONE.CARBON,
      ao: (u, t) => blade ? lerp(.98, .98 - .84 * tip(t), 1 - sstep(0, .65, u)) : .98 });

    // Fair the pitched vane stations back onto regular sections at the fin and
    // at the start of the shoulder. Both adjacent patches see the same widths.
    for (const side of [0, 1]) {
      const strip = patch((u, v) => {
        const uniform = lerp(DUCT_START, VENT_END, (start + u * count) / ventSteps);
        const joint = lerp(edgeStation(i, side), edgeStation(i + 1, side), u);
        const s = lerp(uniform, joint, side ? 1 - v : v);
        const w = side ? lerp(gillOut(s), archWidth(s), v) : GILL_IN * v;
        return [s, w, ductHeight(s, w)];
      });
      emitSurface(mesh, strip, samples, linspace(0, 1, side ? 4 : 3), { zone: ZONE.CARBON, ao: .98 });
    }
    // Carry the actual return skin underneath the blade, rather than leaving
    // the back of the top surface visible through the previous slot.
    if (i <= 3) {
      // Only the free ends of the rolled lip taper to zero. The backing
      // stays below the skin at the sides, where the blade joins the duct.
      const lower = (u, t, amount = 1) => {
        const size = lerp(1, tip(t), sstep5(.67, 1, u));
        // The blade turns up to meet the outboard rail. Its return
        // runs down that wall, then blends into the rolled trailing lip.
        const wall = blade ? sstep5(.77, .94, t) * sstep5(1, .68, u) : 0;
        const axis = vNorm(vLerp(panel.frame(1, t).n, [0, 0, 1], wall));
        return vAdd(point(u, t), vScale(axis, -.0019 * size * amount));
      };
      emitSurface(mesh, patch(lower), samples, ventRows, { flip: true, zone: ZONE.CARBON, ao: .25 });
      if (blade) {
        const nose = {
          frame(u, t) {
            // At the two tips the thickness vanishes. The limiting normal
            // still follows the blade tangent crossed with its return.
            const sv = vSub(lower(0, Math.min(1, t + .0002), u), lower(0, Math.max(0, t - .0002), u));
            const su = vSub(lower(0, t, 1), point(0, t));
            return { p: lower(0, t, u), su, sv, n: vNorm(vCross(su, sv)) };
          },
        };
        emitSurface(mesh, nose, [0, 1], ventRows, { flip: true, zone: ZONE.CARBON, ao: .22 });
      }
    }
    if (i <= 2) {
      const rows = ventRows.map(t => {
        const { p, n, sv } = panel.frame(1, t);
        return { p, n, out: vNorm(vCross(sv, n)), size: tip(t) };
      });
      rolledEdge(mesh, rows, { r: .00085, depth: .0019, under: 0, aoEnd: .25 });
    }
    start += count;
  }
  // The inner wall of the airbox passes under the slots. Leave room between
  // it and the overhanging blades for the rear-facing passages.
  const plenum = patch((u, t) => {
    const s = lerp(.149, .50, u), w = lerp(.010, gillOut(s) + .005, t);
    // Allow for the returned laminate below the vane and the extra
    // pitch of the first blade. Carry the clearance around the tips.
    const turn = sstep5(0, .074, t) * sstep5(0, .074, 1 - t) * sstep5(0, .056, u);
    return [s, w, ductHeight(s, w) - lerp(.0036, .0195, turn)];
  });
  emitSurface(mesh, plenum, [...linspace(0, .10, 4), ...linspace(.10, 1, 8).slice(1)], [...linspace(0, .095, 6), ...linspace(.095, .91, 10).slice(1), ...linspace(.91, 1, 6).slice(1)], { zone: ZONE.CARBON, ao: .18 });
}

function addDuct(mesh, roof, footprint) {
  const rails = seatRails(roof);
  const skin = patch((u, t) => ductPoint(u, t, rails), true);
  const us = ductStations.map(s => (s - DUCT_START) / (DUCT_END - DUCT_START));
  const side = [...linspace(ventSide, ARCH, 10), ...linspace(ARCH, .95, 7).slice(1), ...linspace(.95, 1, 4).slice(1)];
  const forward = [...ventSection(DUCT_START), ...side.slice(1)];
  // Only the first section has the concentrated samples at both ends
  // of each vent. Follow the uncut crown at even intervals aft of it.
  const joint = [...ventSection(VENT_END), ...side.slice(1)];
  const aft = [...linspace(0, ventSide, 12), ...side.slice(1)];
  const carbon = { zone: ZONE.CARBON, ao: (_, v) => lerp(.98, .86, sstep5(.75, 1, v)) };
  emitSurface(mesh, skin, us.slice(0, ventSteps + 1), side, carbon);
  emitRows(mesh, skin, us.slice(ventSteps), u => u === us[ventSteps] ? joint : aft, carbon);
  const edge = (u, samples, sign) => samples.map(t => {
    const { p, n, sv } = skin.frame(u, t);
    return { p, n, out: vScale(vNorm(vCross(sv, n)), sign), size: lerp(1, .12, sstep5(.74, 1, t)) };
  });
  const collar = { r: .0018, depth: .0075, under: .0040 };
  rolledEdge(mesh, edge(1, aft, 1), collar);
  addSeat(mesh, aft, t => {
    const { p, n, out, size } = edge(1, [t], 1)[0];
    return vAdd(p, vScale(vAdd(vScale(n, collar.depth), vScale(out, collar.under)), -size));
  });
  rolledEdge(mesh, edge(0, forward, -1), { r: .00042, depth: .0026, under: .0012 });
  addLouvres(mesh);
  addIntake(mesh, forward, rails, roof, footprint);
}

// ---- Intake -----------------------------------------------------------------------------------------
// A mildly squared ellipse in a swept plane. The lower lip reaches forward,
// with a distinct undercut before the boot flares back out onto the roof.
const MOUTH = { h: 1.0195, rise: .0395, breadth: .1095, turn: 2.20 };
function aperture(a) {
  const x = Math.sin(a), y = Math.cos(a), k = (Math.abs(x) ** 2.16 + Math.abs(y) ** 2.16) ** (-1 / 2.16);
  const z = MOUTH.rise * k * y;
  return [.0366 + .555 * z, MOUTH.breadth * x * k, MOUTH.h + z];
}
// The contact curve runs from the foot of the duct to the centre of the
// lower lip. Invert along its longer axis at each end for the cut in the roof.
const seatLine = [[0, INLET, creaseEdge(INLET)], [.12, .1307, .1661], [.24, .110, .1626], [.37, .085, .1520],
  [.50, .064, .1392], [.62, .046, .123], [.76, .030, .094], [.90, .020, .047], [1, .017, 0]];
const station = cubicPts(seatLine.map(([t, s]) => [t, s]), 0, 0);
const breadth = cubicPts(seatLine.map(([t, , w]) => [t, w]), .062, -.475);
function inletAt(s, w) {
  const front = s < .046, axis = front ? breadth : station, target = front ? w : s;
  let a = front ? .62 : 0, b = front ? 1 : .62;
  for (let i = 0; i < 24; i++) {
    const k = (a + b) / 2;
    if (axis.eval(k) < target) b = k; else a = k;
  }
  const t = (a + b) / 2;
  return { t, distance: front ? station.eval(t) - s : w - breadth.eval(t) };
}

function addIntake(mesh, rows, rails, roof, footprint) {
  const turn = MOUTH.turn;
  // Around the neck a straight loft to the rim pinches the two corners.
  // Fair the two intermediate rings together with the length of the first
  // tangent, keeping the mouth and roof perimeter fixed. Each row gives
  // angle in radians, reach in mm and two S/W/H controls in mm.
  const heading = cubicPts([[0, Math.atan(creaseW.deriv(INLET))], [.12, .55], [.26, 1.37], [.40, 1.86], [.63, 2.42], [.83, 2.86], [1, Math.PI]], -.12);
  const neck = [
    [1.29, 22.004, 96.229, 121.474, 1029.320, 45.394, 124.804, 1034.383],
    [1.475, 25.691, 89.910, 124.758, 1022.489, 39.432, 128.130, 1025.139],
    [1.64, 27.643, 88.376, 125.423, 1013.421, 36.152, 128.542, 1015.180],
    [1.79, 28.551, 89.842, 125.175, 989.437, 35.041, 125.084, 1009.576],
    [1.935, 22.855, 91.947, 129.536, 970.778, 32.488, 116.331, 1007.149],
    [2.055, 8.129, 89.939, 132.104, 967.964, 29.516, 109.911, 1003.130],
    [2.139, 7.000, 86.460, 127.227, 965.188, 30.540, 110.195, 999.573],
    [2.2, 7.000, 83.367, 136.532, 957.572, 29.388, 95.853, 987.445],
    [2.268, 8.903, 82.635, 138.022, 952.755, 28.167, 90.138, 982.486],
    [2.36, 9.009, 71.601, 123.330, 953.630, 19.799, 88.008, 989.890],
    [2.468, 7.000, 74.288, 113.106, 950.511, 16.226, 86.580, 987.760],
    [2.56, 7.000, 76.316, 111.600, 946.242, 13.741, 75.820, 985.227],
    [2.65, 9.107, 72.559, 111.184, 944.517, 13.938, 66.172, 983.124],
    [2.815, 14.793, 57.048, 106.432, 949.171, 15.534, 46.587, 980.261],
    [2.978, 7.000, 40.327, 77.188, 957.234, 20.882, 22.006, 976.027],
    [Math.PI, 7.000, 32.204, -0.000, 964.479, 20.677, -0.000, 974.201],
  ];
  const rings = neck[0].slice(1).map((_, j) => cubicPts(neck.map(q => [q[0], .001 * q[j + 1]]), null, j === 2 || j === 5 ? null : 0));
  const curves = new Map();
  function contour(a) {
    if (curves.has(a)) return curves.get(a);
    const t = a / turn, lip = aperture(a);
    let root, departure;
    if (t <= 1) {
      root = ductSection(INLET, t, rails);
      departure = vNorm(vSub(root, ductSection(INLET + .0002, t, rails)));
    } else {
      const k = (a - turn) / (Math.PI - turn), s = station.eval(k), w = breadth.eval(k);
      root = [s, w, roof(s, w)];
      const ds = -Math.cos(heading.eval(k)), dw = -Math.sin(heading.eval(k)), e = .0005;
      departure = vNorm([ds, dw, (roof(s + ds * e, w + dw * e) - roof(s - ds * e, w - dw * e)) / (2 * e)]);
    }
    const length = vLen(vSub(lip, root));
    const blend = sstep5(neck[0][0], 1.64, a), shoulder = Math.sin(a) ** 2;
    const location = (j, x) => blend ? lerp(x, rings[j].eval(a), blend) : x;
    const first = vAdd(root, vScale(departure, location(0, .26 * length)));
    const base = vAdd(root, vScale(departure, .53 * length));
    base[1] += .008 * shoulder;
    const second = base.map((x, j) => location(1 + j, x));
    const roll = [lip[0] - .001, lip[1] + .005 * Math.sin(a) + .014 * shoulder, lip[2] + .0078 * Math.cos(a)].map((x, j) => location(4 + j, x));
    const tangent = [lip[0] - .0048 - .0018 * shoulder * (1 - sstep5(1.68, 2.36, a)), lip[1], lip[2]];
    const controls = [root, first, second, roll, tangent, lip];
    curves.set(a, controls);
    return controls;
  }
  const face = patch((u, v) => {
    const c = contour(v * Math.PI), p = 1 - u;
    return [0, 1, 2].map(i => p ** 5 * c[0][i] + 5 * p ** 4 * u * c[1][i] + 10 * p ** 3 * u ** 2 * c[2][i]
      + 10 * p ** 2 * u ** 3 * c[3][i] + 5 * p * u ** 4 * c[4][i] + u ** 5 * c[5][i]);
  }, true);
  const arc = [...rows.map(t => t * turn / Math.PI), ...linspace(turn / Math.PI, 1, 28).slice(1)];
  // The roof provides the complete first ring, including every clipped
  // edge crossing. The rest of the throat keeps its own radial spacing.
  const feet = new Map(footprint.map(([k, f]) => [lerp(turn / Math.PI, 1, k), f]));
  const landing = [...rows.map(t => t * turn / Math.PI), ...feet.keys()];
  const bands = [0, .04, .085, .13, .181, .228, .275, .322, .369, .425, .49, .56, .64, ...linspace(.72, 1, 8)];
  const middle = [...arc.filter(v => v * Math.PI < 1.57), ...linspace(1.61 / Math.PI, 2.08 / Math.PI, 12),
    ...linspace(2.08 / Math.PI, 2.32 / Math.PI, 15).slice(1), ...linspace(2.32 / Math.PI, .80, 6).slice(1), ...linspace(.80, 1, 15).slice(1)];
  const boot = { frame(u, v) {
    if (u || !feet.has(v)) return face.frame(u, v);
    const { p, n } = feet.get(v);
    return { p, n: vScale(n, -1) };
  } };
  emitRows(mesh, boot, bands, u => u === 0 ? landing : u <= .64 ? middle : arc, { flip: true, zone: ZONE.CARBON,
    ao: (u, v) => lerp(1, .96, sstep5(.56, .70, v) * sstep5(.45, 0, u)) });
  const join = rows.map(t => {
    const { p, n, sv } = face.frame(0, t * turn / Math.PI);
    return { p, n: vScale(n, -1), out: vNorm(vCross(n, sv)), size: lerp(1, .12, sstep5(.74, 1, t)) };
  });
  rolledEdge(mesh, join, { r: .00042, depth: .0026, under: .0012 });
  const seal = patch((u, t) => {
    const s = lerp(INLET - .0012, DUCT_START + .0012, u), p = ductSection(s, t, rails);
    const n = vScale(face.frame(0, t * turn / Math.PI).n, -1);
    return vAdd(p, vScale(n, -.0022));
  }, true);
  emitSurface(mesh, seal, [0, 1], rows, { zone: ZONE.TRIM, ao: .18 });

  const inside = patch((u, v) => {
    const lip = aperture(v * Math.PI), fade = sstep5(0, 1, u);
    return [lerp(lip[0], .265, u), lip[1] * (1 - .135 * fade), lerp(lip[2], MOUTH.h, .22 * fade) - .011 * fade];
  }, true);
  emitSurface(mesh, inside, linspace(0, 1, 8), arc, { flip: true, zone: ZONE.CARBON,
    ao: u => lerp(.74, .06, sstep5(0, .62, u)) });
  const first = mesh.vertexCount, indices = mesh.i.length, normal = [-1, 0, 0];
  const centre = mesh.v([.265, 0, MOUTH.h - .011], normal, ZONE.TRIM, .065);
  const rim = arc.map(v => mesh.v(inside.frame(1, v).p, normal, ZONE.TRIM, .065));
  for (let i = 1; i < rim.length; i++) mesh.tri(centre, rim[i - 1], rim[i]);
  mesh.mirrorRange(first, indices);
}

// ---- Fin --------------------------------------------------------------------------------------------
const finTop = pchipPts([[.146, 1.0738], [.183, 1.0770], [.36, 1.0855], [.5365, 1.0923], [.713, 1.0990], [.89, 1.1038], [1.00, 1.1044], [1.067, 1.1040],
  [1.12, 1.1030], [1.155, 1.1010], [1.187, 1.0970], [1.217, 1.0905], [1.261, 1.0715], [1.305, 1.0414], [1.3495, 1.0007], [1.420, .9334],
  [1.491, .8643], [1.5525, .8040], [1.562, .7985]]);
function addFin(mesh) {
  const S0 = .146, S1 = 1.562, half = .0024, tip = .0022, root = .0065;
  const point = (u, v) => {
    const s = lerp(S0, S1, u), base = crownH(s) - .00015;
    const rise = Math.max(.0006, finTop.eval(s) - base), ends = Math.sqrt(1 - clamp(1 - (s - S0) / .030, 0, 1) ** 2);
    const nose = s - S0 < .030 ? ends : 1, tailGap = (S1 - s) / .011, tail = tailGap < 1 ? Math.sqrt(Math.max(0, 1 - (1 - tailGap) ** 2)) : 1;
    const k = nose * tail, r = Math.min(root, rise * .45), cap = Math.min(tip, rise * .25) * k, t = half * k;
    if (v < .30) { const a = v / .30 * Math.PI / 2; return [s, t + r * k * (1 - Math.sin(a)), base + r * (1 - Math.cos(a))]; }
    if (v < .75) return [s, t, lerp(base + r, base + rise - cap, (v - .30) / .45)];
    const a = (v - .75) / .25 * Math.PI / 2;
    return [s, t * Math.cos(a), base + rise - cap + cap * Math.sin(a)];
  };
  const us = [...linspace(0, 1, 11).map(x => .022 * x ** 2), ...linspace(.022, .64, 22).slice(1), ...linspace(.64, .82, 22).slice(1), ...linspace(.82, .985, 14).slice(1), ...linspace(0, 1, 13).slice(1).map(x => 1 - .015 * (1 - x) ** 2)];
  const vs = [...linspace(0, .30, 7), ...linspace(.30, .75, 4).slice(1), ...linspace(.75, 1, 5).slice(1)];
  const fin = patch(point);
  const surface = { frame(u, v) {
    const frame = fin.frame(u, v);
    // Each round cap contracts to a pole. Its transverse derivative vanishes
    // there, leaving the longitudinal limiting normal (before the winding flip).
    if ((u === 0 || u === 1) && v >= .75) frame.n = [u === 0 ? 1 : -1, 0, 0];
    return frame;
  } };
  emitSurface(mesh, surface, us, vs, { flip: true, zone: ZONE.CARBON, ao: (_, v) => lerp(.82, .98, sstep5(0, .35, v)) });
}

// ---- Tailpipe ---------------------------------------------------------------------------------------
const pipeUp = vNorm([-PIPE.run, 0, PIPE.rise]), pipeAxis = vNorm([PIPE.rise, 0, PIPE.run]);
const onPipe = (u, w, d) => [PIPE.centre[0] + pipeUp[0] * u + pipeAxis[0] * d, w, PIPE.centre[2] + pipeUp[2] * u + pipeAxis[2] * d];
const rimAt = a => {
  const c = Math.cos(a), s = Math.max(0, Math.sin(a)), p = 2 / PIPE.power;
  return [pipeLength * Math.sign(c) * Math.abs(c) ** p, PIPE.breadth * s ** p];
};
// The seat picks up the returned carbon collar vertex for vertex. At the
// haunches the transverse section rolls naturally into the channel by lofting
// heights relative to the floor. The lower arc of the pipe sits in that floor.
function addSeat(mesh, samples, collar) {
  const seat = patch((u, t) => {
    const a = 2 * t, [x, w] = rimAt(a), edge = collar(t);
    const inner = onPipe(x * 1.003, w * 1.003, -.0090);
    const p = vAdd(vLerp(inner, edge, u), vScale(pipeAxis, -.0110 * u * (1 - u)));
    const clearance = q => q[2] - tubHeight(q[0], q[1]);
    const delta = lerp(clearance(inner), clearance(edge), u);
    // A C2 fillet dies out against the carbon crease. Its radius shrinks
    // as it approaches the return, which has to follow the cut edge exactly.
    const radius = .0080 * (1 - sstep(.64, 1, u));
    const q = delta > 0 && delta < radius ? delta / radius : 1;
    const rise = delta * q * q * (6 - 8 * q + 3 * q * q);
    p[2] = lerp(p[2], tubHeight(p[0], p[1]) + rise, sstep5(1.22, 1.84, a));
    return p;
  }, true);
  emitSurface(mesh, seat, linspace(0, 1, 7), samples, { flip: true, zone: ZONE.CARBON,
    ao: (u, t) => lerp(lerp(.69, .35, sstep(.05, 1, u)), .914, sstep5(.56, .99, t)) });
}

// A rolled metal wall at the swept opening, becoming a horizontal passage
// forward of the exit. Loft the crown and floor independently through the bend.
function addTailpipe(mesh) {
  const L = pipeLength, M = ZONE.METAL, C = ZONE.CHROME;
  const vs = linspace(0, 1, 46);
  const lip = [[1.012, -.0165, M, .35], [1.011, -.0060, M, .70], [1.008, -.0016, C, .90],
    [1, 0, C, 1], [.990, -.0006, C, 1], [.980, -.0026, M, .95], [.972, -.006, M, .90]];
  const l = lip.length - 1, lipRails = [0, 1, 3].map(i => pchipPts(lip.map((row, j) => [j / l, row[i]])));
  const rim = patch((u, v) => {
    const [x, w] = rimAt(v * Math.PI), k = lipRails[0].eval(u);
    return onPipe(x * k, w * k, lipRails[1].eval(u));
  }, true);
  emitSurface(mesh, rim, linspace(0, 1, l + 1), vs, { zone: u => lip[Math.round(u * l)][2], ao: u => lipRails[2].eval(u) });

  const top = rim.frame(1, 0).p, bottom = rim.frame(1, 1).p;
  // Crown s/h, floor s/h, half width, cavity occlusion.
  const rings = [[top[0], top[2], bottom[0], bottom[2], PIPE.breadth * .972, .90],
    [1.5946, .7596, 1.7265, .6372, .0782, .86], [1.5890, .7550, 1.7090, .6347, .0765, .77],
    [1.5790, .7505, 1.6840, .6348, .0744, .65], [1.5590, .7452, 1.6480, .6371, .0724, .48],
    [1.5280, .7394, 1.5960, .6412, .0697, .28], [1.4860, .7338, 1.5360, .6422, .0669, .13],
    [1.4360, .7250, 1.4630, .6365, .0630, .06], [1.3700, .7150, 1.3700, .6250, .0600, .025]];
  const rails = rings[0].map((_, k) => cubicPts(rings.map((row, i) => [i / (rings.length - 1), row[k]])));
  const pipe = patch((u, v) => {
    const [x, w] = rimAt(v * Math.PI), f = (1 + x / L) / 2;
    const [s0, h0, s1, h1, width] = rails.map(c => c.eval(u));
    return [lerp(s1, s0, f), w * width / PIPE.breadth, lerp(h1, h0, f)];
  }, true);
  emitSurface(mesh, pipe, linspace(0, 1, 19), vs, { zone: M, ao: u => rails[5].eval(u) });
  const first = mesh.vertexCount, indices = mesh.i.length;
  const end = (p) => mesh.v(p, [1, 0, 0], ZONE.TRIM, .025);
  const centre = end([1.37, 0, .67]), back = vs.map(v => end(pipe.frame(1, v).p));
  for (let i = 1; i < back.length; i++) mesh.tri(centre, back[i], back[i - 1]);
  mesh.mirrorRange(first, indices);

  // Carry the divider back through the bend, with a rounded leading edge that
  // runs down and disappears smoothly into the floor of the pipe.
  const crown = pchipPts(rings.map(row => row.slice(0, 2)).reverse());
  const floor = pchipPts(rings.map(row => row.slice(2, 4)).reverse());
  const edge = k => onPipe(L * lerp(.973, -.286, k), 0, -.0036 - .011 * k - .056 * k ** 9);
  const ks = linspace(0, 1, 24), half = .0012;
  const divider = patch((k, v) => {
    const p = edge(k), s = lerp(p[0], 1.37, v);
    const height = j => crown.eval(Math.min(j, top[0]));
    const f = (p[2] - floor.eval(p[0])) / (height(p[0]) - floor.eval(p[0]));
    return [s, half, lerp(floor.eval(s), height(s), f)];
  });
  emitSurface(mesh, divider, ks, linspace(0, 1, 8), { zone: M, ao: (_, v) => lerp(.75, .05, sstep(0, .65, v)) });
  const bead = patch((k, v) => {
    const tangent = vSub(edge(k + .0001), edge(k - .0001)), normal = vNorm(vCross(tangent, [0, 1, 0]));
    const a = v * Math.PI * .5;
    return vAdd(edge(k), vAdd(vScale(normal, half * Math.sin(a)), [0, half * Math.cos(a), 0]));
  });
  emitSurface(mesh, bead, ks, linspace(0, 1, 6), { flip: true, zone: C, ao: k => lerp(.95, .34, sstep(.86, 1, k)) });
}

// Dark strip behind the open joints beside the channel, so no daylight shows through them.
function addJointBacking(mesh) {
  const strip = patch((u, v) => {
    const s = lerp(1.50, 2.2315, u), d = lerp(-.005, .005, v), edge = creaseW.eval(s);
    const floor = tubHeight(s, edge + Math.min(d, 0));
    const flank = creaseH.eval(s) + d * creaseSlope.eval(s);
    return [s, edge + d, lerp(floor, flank, sstep5(-.002, .002, d)) - .004];
  });
  emitSurface(mesh, strip, linspace(0, 1, 40), [0, .25, .5, .75, 1], { zone: ZONE.TRIM, ao: .2 });
}

function addSpine(mesh, roof, footprint) {
  mesh.label('gills');
  addGills(mesh, roof);
  mesh.label('duct');
  addDuct(mesh, roof, footprint);
  mesh.label('fin');
  addFin(mesh);
  mesh.label('jointBacking');
  addJointBacking(mesh);
  mesh.label('tailpipe');
  addTailpipe(mesh);
}

export { INLET, inletAt, ductStations, creaseEdge, sdfPipe, coverHeight, sdfGill, addSpine };
