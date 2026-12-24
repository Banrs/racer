// The vane behind the front wheel, which hangs from the roof of the opening there, and its shelf (003, 004, 006, 009, 011).
// Car frame [s aft, w right, h up] in metres; tables are in mm where they say so.
import { bezier, clamp, columns, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { addJoint, closeRing, curveThrough, mmCurve, offset } from './carbonDetails.js';
import { loft, screw, sheet, spaced } from './rearShapes.js';
import { addMouth, lip, roofAt } from './mouth.js';
import { ZONE } from '../../carslot.js';

// ---- Vane ---------------------------------------------------------------------------------------------

// A sheet that leaves the wheel tub along the car, sweeps out across the wake of the wheel and turns back along the car before it
// ends, so that from behind its outer face shows beside the rear edge. Every level is one S curve: h, then s and w of the rear
// edge, the bow in the middle and w at the front, in mm, and the slope dw/ds at the rear edge in thousandths. Below h 85, where the
// rear corner is cut round, the curve goes on to where the edge would be without it.
const NOSE = -1.290;
const [edgeS, edgeW, slope, bow, frontW] = columns([
  [20, -286.2, 1010, 470, -4, 588], [36, -286.2, 1012, 460, -4, 588], [62, -286.2, 1014.8, 400, -7, 588], [85, -286.2, 1018, 330, -10, 589],
  [111, -283.6, 1018, 250, -14, 590.5], [140, -283.9, 1011.4, 180, -18, 592],
  [170, -287.6, 998.8, 110, -21, 592.4], [195, -294.9, 985.7, 70, -24, 593], [220, -307.5, 973.4, 40, -27, 593.1],
  [265, -342, 955.1, 30, -31, 594.3], [306, -381.2, 937.7, 40, -34, 596.2], [365, -444.8, 911.8, 80, -37, 597.6],
  [420, -508, 888.8, 160, -39, 599], [460, -555, 873.8, 240, -36, 600], [500, -602, 861, 300, -29.5, 601],
  [535, -643, 852, 330, -23, 601], [558, -670.2, 847.4, 340, -19, 601.5], [580, -696.5, 844.2, 340, -16, 602],
  [598, -707.8, 843.4, 340, -14.5, 602], [612, -704.5, 844, 340, -14.5, 602],
], pchipPts, 1000);
const cornerS = pchipPts([[.022, -.336], [.036, -.330], [.062, -.318], [.0626, -.311], [.064, -.3045], [.067, -.2983], [.072, -.2926], [.078, -.2886], [.085, -.2862]]);
const tailEdge = h => (h < .085 ? cornerS : edgeS).eval(h);

// Front edge by the height and lower edge by the station. From the tray's end the front edge runs round the lower corner; upwards it
// leans back in one curve (004) until it stands upright, .60 out from the middle (001, 002). The lower edge is level and rises beside
// the tyre (003, 004).
const front = pchipPts([[.0230, -1.252], [.0245, -1.261], [.0275, -1.271], [.0380, -1.284], [.0500, -1.290], [.0600, -1.2835], [.0700, -1.2725],
  [.0820, -1.2640], [.0930, -1.2580], [.110, -1.2495], [.129, -1.2410], [.163, -1.2275], [.196, -1.2150], [.238, -1.2050], [.300, -1.1995], [.565, -1.1985], [.612, -1.195]]);
const lower = pchipPts([[-1.300, .0236], [-.985, .0234], [-.957, .0252], [-.932, .0318], [-.907, .0412], [-.880, .0508], [-.855, .0575],
  [-.830, .0610], [-.800, .0620], [-.300, .0620]]);

// The vane's foot turns outwards: how far at the lower edge, by the station in mm. It runs out at the height LEVEL. Solved from the
// lower edge in 002 and 007 at the heights that 003 and 004 give it; behind -715 the floor hides it.
const foot = mmCurve([[-1300, 0], [-1284, 5], [-1268, 9], [-1230, 10.5], [-1186, 11], [-1147, 13.5], [-1119, 18], [-1079, 26], [-1045, 36],
  [-1018, 43.5], [-986, 50], [-955, 55.5], [-915, 59.5], [-860, 60], [-715, 60], [-600, 50], [-500, 32], [-400, 9], [-330, 0]]);
const LEVEL = .105;
const flare = (s, h) => foot.eval(clamp(s, -1.3, -.33)) * clamp((LEVEL - h) / (LEVEL - lower.eval(s)), 0, 1) ** 2;

function vaneWidth(s, h) {
  const z = clamp(h, .020, .612), run = edgeS.eval(z) - NOSE, r = clamp((s - NOSE) / run, 0, 1.02), q = 1 - r;
  return frontW.eval(z) * (1 + 2 * r) * q * q + edgeW.eval(z) * r * r * (3 - 2 * r) - slope.eval(z) * run * r * r * q
    + 16 * bow.eval(z) * (r * q) ** 2 + flare(s, h);
}
const onVane = (s, h) => [s, vaneWidth(s, h), h];

// Direction away from the vane on its outer side.
function vaneNormal(s, h) {
  const d = .001;
  return vNorm([vaneWidth(s - d, h) - vaneWidth(s + d, h), 2 * d, vaneWidth(s, h - d) - vaneWidth(s, h + d)]);
}

// The upper edge of the vane by the station: where the rounds into the roof of the opening start.
const rise = pchipPts([[-1.195, .036], [-.950, .034], [-.770, .026], [-.730, .018], [-.700, .013]]);
const upper = pchipPts(linspace(-1.195, -.700, 13).map(s => [s, roofAt(s, vaneWidth(s, .600)).h - rise.eval(s)]));
const VANE_HALF = .0019;

// The vane's front edge is a solid 17 mm wide, square to the car (001, 002: h 90 to 350). From there the outer face draws in
// until the sheet has its even thickness, and so it does towards the roof and the foot.
const SOLID = .0130, TAPER = .150;
const solid = (s, h) => SOLID * (1 - sstep5(.004, TAPER, s - front.eval(clamp(h, .110, .612)))) * sstep(.045, .092, h) * (1 - sstep(.40, .54, h));
const halfVane = (s, h) => VANE_HALF + solid(s, h) / 2;
// Middle of the vane between its faces { p, n }, n to the inside.
function vaneMiddle(s, h) {
  return { p: [s, vaneWidth(s, h) + solid(s, h) / 2, h], n: vScale(vaneNormal(s, h), -1) };
}

// Point of the vane at the fractions u of the way back and t of the way up. The foot takes the share FOOT of t.
const FOOT = .2;
function vanePoint(u, t) {
  let h = .3, s = -.7;
  for (let i = 0; i < 12; i++) {
    s = lerp(front.eval(h), tailEdge(h), u);
    h = t < FOOT ? lerp(lower.eval(s), LEVEL, t / FOOT) : lerp(LEVEL, upper.eval(s), (t - FOOT) / (1 - FOOT));
  }
  return onVane(s, h);
}

// Points { p, n } of the vane's inner and of its outer face, and its front edge at the height h as { outer, inner }.
function insideVane(s, h) {
  const { p, n } = vaneMiddle(s, h);
  return { p: offset(p, n, halfVane(s, h)), n };
}
function outsideVane(s, h) {
  const { p, n } = vaneMiddle(s, h), out = vScale(n, -1);
  return { p: offset(p, out, halfVane(s, h)), n: out };
}
function vaneFront(h) {
  const s = front.eval(h);
  return { outer: outsideVane(s, h).p, inner: insideVane(s, h).p };
}

// The vane widens into the roof of the opening on both faces and round its two edges (003, 006, 011). The rounds start `rise` below
// the roof; their widths are given by the way u back. Beside the rear edge the lip leaves little room outside, and behind it the round
// ends ahead of the joint in the jamb.
const AHEAD = .014, AFT = .0045;
const outerRound = pchipPts([[0, .017], [.87, .013], [.95, .007], [1, .001]]);
const innerRound = pchipPts([[0, .012], [.06, .021], [.15, .029], [.30, .034], [.50, .034], [.80, .025], [.92, .016], [1, .012]]);

// The round from the vane's upper border `mid` into the roof, at the fraction u of the way back. `turn` is its direction off the vane
// in half turns, from the outer face over the front edge. `inward` is the normal of the inner face, `below` the vane's next point down.
function roundUp({ p: mid, n: inward }, below, u, turn) {
  const n = vScale(inward, -1), out = vNorm([n[0], n[1], 0]), ahead = [-out[1], out[0], 0];
  const c = Math.cos(Math.PI * turn), d = Math.sin(Math.PI * turn);
  const reach = 1 / Math.hypot(c / (c > 0 ? outerRound : innerRound).eval(u), d / (d > 0 ? AHEAD : AFT));
  const skin = vNorm(vAdd(vScale(n, c), vScale(ahead, d))), level = vAdd(vScale(out, c), vScale(ahead, d));
  const from = offset(mid, skin, VANE_HALF), end = offset(from, level, reach), roof = roofAt(end[0], end[1]);
  // The last point lies just inside the roof and meets it along its slope.
  const to = [end[0], end[1], roof.h + .0002], slope = [level[0], level[1], -vDot(level, roof.n) / roof.n[2]];
  const leave = offset(from, vNorm(vSub(mid, below)), .55 * (to[2] - from[2])), arrive = offset(to, slope, -.55 * reach);
  return linspace(0, 1, 8).map(t => ({ p: bezier(from, leave, arrive, to, t), n: t === 0 ? skin : t === 1 ? roof.n : undefined }));
}

// Joint of the tray's flange on the inner face (009) and the joints of the outer one (002), as lines of [s, h] in mm. The tyre hides
// the outer joint behind -968; it is drawn on, level, to the rising lower edge.
const INNER_JOINT = [[-1242, 124], [-1204, 108.8], [-1175, 102.3], [-1150, 97.6], [-1110, 91.3], [-1060, 89.7], [-954, 89.5]];
const OUTER_JOINT = [[-1124, 49.7], [-1083, 49.1], [-1035, 48.8], [-968, 48.2], [-892, 48]];
const FLANGE_JOINT = [[-1262, 74], [-1200, 64], [-1137, 58], [-1128, 54.5], [-1134, 48.4], [-1142, 42.2], [-1152, 37.2], [-1168, 31.4], [-1185, 29], [-1210, 29], [-1262, 28]];
const alongVane = (face, line, sag = .0002) => {
  const at = curveThrough(line.map(q => [...q, 0]), 1000, pchipPts), place = t => face(...at(t));
  return spaced(t => [place(t).p], 0, at.end, sag, .06).map(place);
};

function addVane(mesh) {
  const back = spaced(u => [0, .05, .15, .3, .6, .9].map(t => vanePoint(u, t)), 0, 1, .0005, .10);
  const levels = (from, to) => spaced(t => [.04, .12, .2, .3, .5, .75, 1].map(u => vanePoint(u, t)), from, to, .0004, .10);
  const up = [...levels(0, FOOT), ...levels(FOOT, 1).slice(1)], top = up.length - 1;
  const net = back.map(u => up.map(t => { const [s, , h] = vanePoint(u, t); return vaneMiddle(s, h); }));
  // The front edge is closed by the tray's end, which runs up it from the tray to where the sheet has its even thickness.
  const covered = h => h > .055 && h < .525;
  sheet(mesh, net, {
    half: ([s, , h]) => halfVane(s, h),
    open: (i, j, k, l) => (j !== top || l !== top) && (i + k > 0 || !(covered(net[0][j].p[2]) && covered(net[0][l].p[2]))),
  });
  // Once round the top: the outer face forward, the front edge, the inner face back, the rear edge.
  const round = (i, turn) => roundUp(net[i][top], net[i][top - 1].p, back[i], turn), last = back.length - 1, all = [...back.keys()];
  const around = closeRing([...all.toReversed().map(i => round(i, 0)), round(0, 1 / 3), round(0, 2 / 3), ...all.map(i => round(i, 1)),
    round(last, 4 / 3), round(last, 5 / 3)]);
  loft(mesh, around[0].map((_, k) => around.map(column => column[k])), { ao: .85, ends: [false, false] });
  // Two oval fixings of the shelf on the inner side, and those of the tray's flange at the vane's foot in the wheelhouse.
  const fixings = [[-.752, .296, .0042], [-.908, .282, .0042], [-1.174, .0926, .0036], [-1.0955, .0801, .0036], [-1.0704, .0796, .0036]];
  for (const [s, h, radius] of fixings) { const { p, n } = insideVane(s, h); screw(mesh, p, n, radius); }
  addJoint(mesh, alongVane(insideVane, INNER_JOINT));
  for (const line of [OUTER_JOINT, FLANGE_JOINT]) addJoint(mesh, alongVane(outsideVane, line));
}

// ---- Shelf --------------------------------------------------------------------------------------------

// The floor of the opening: a thin sheet from the painted leg to the vane. 011 gives its plan, 003 and 004 its rear edge, which
// turns along the vane and runs out into it, and 006 the lower front edge. Middle surface, in mm.
const SHELF_HALF = .0016;
const rearEdge = curveThrough([[-947, 961, 299], [-930, 948, 299], [-905, 932.5, 299.3], [-860, 909, 300.7], [-805, 881.5, 302.8], [-766, 863.5, 304.4], [-740, 854, 305.6],
  [-715, 849, 306.6], [-690, 847.5, 307.4], [-660, 850, 308.2], [-630, 856.5, 308.8], [-600, 867, 309.2], [-565, 880, 309.5]]);
const frontEdge = curveThrough([[-1149, 948, 298.5], [-1153, 930, 291], [-1157, 906, 283], [-1100, 822, 280], [-1043, 738, 278.5], [-988, 657, 277.5]], 1000, pchipPts);

// Rows run from the leg (v = 0) to the vane (v = 1), u goes from the front edge to the rear one.
function shelfPlace(u, v) {
  const p = vLerp(frontEdge(v * frontEdge.end), rearEdge(v * rearEdge.end), u);
  return v < 1 ? p : onVane(p[0], p[2]);
}
function shelfUp(u, v) {
  const d = .004, along = vSub(shelfPlace(Math.min(1, u + d), v), shelfPlace(Math.max(0, u - d), v));
  const n = vNorm(vCross(vSub(shelfPlace(u, Math.min(.999, v + d)), shelfPlace(u, Math.max(0, v - d))), along));
  return n[2] > 0 ? n : vScale(n, -1);
}

// Rings of the shelf: across the flat sheet, then through the flare into the vane, to one that lies just inside the vane.
const FLAT = linspace(0, 1, 9), FLARE = linspace(0, 1, 7).slice(1), LAST_RING = FLAT.length + FLARE.length;

// Point { p, n } of ring k on the upper (side 1) or the lower face (-1). The sheet flares into the vane with a wide round above and a
// tight one below, which shrink to nothing where the rear edge runs out.
function shelfFace(u, side, k) {
  const end = shelfPlace(u, 1), full = 1 - sstep(.45, 1, u), rise = side > 0 ? lerp(.003, .030, full) : lerp(.002, .012, full);
  const start = 1 - Math.min(.5, rise / vLen(vSub(shelfPlace(u, .96), end)) * .04);
  const onSheet = v => { const n = vScale(shelfUp(u, v), side); return { p: offset(shelfPlace(u, v), n, SHELF_HALF), n }; };
  if (k < FLAT.length) return onSheet(start * FLAT[k]);
  const onSkin = (h, out) => { const n = vaneNormal(end[0], h); return { p: offset(onVane(end[0], h), n, VANE_HALF + out), n }; };
  const top = end[2] + side * (SHELF_HALF + rise);
  if (k === LAST_RING) return onSkin(top, -.0003);
  const a = onSheet(start), b = onSkin(top, .0001), corner = onSkin(end[2] + side * SHELF_HALF, 0).p, t = FLARE[k - FLAT.length];
  return { p: bezier(a.p, vLerp(a.p, corner, .6), vLerp(b.p, corner, .6), b.p, t), n: vNorm(vLerp(a.n, b.n, t)) };
}

// Round edge of ring k at the front (u = 0) or the rear (u = 1), from the face `from` to the other, bulging in the plane of the sheet.
function shelfHem(k, u, from) {
  const [a, b] = [from, -from].map(side => shelfFace(u, side, k)), middle = vLerp(a.p, b.p, .5);
  const half = vScale(vSub(a.p, b.p), .5), up = vNorm(half);
  const back = vSub(a.p, shelfFace(u ? .97 : .03, from, k).p), out = vNorm(vSub(back, vScale(up, vDot(back, up))));
  const bulge = k === LAST_RING ? 0 : SHELF_HALF * Math.min(1, SHELF_HALF / vLen(half));
  return [.2, .5, .8].map(t => {
    const c = Math.cos(Math.PI * t), d = Math.sin(Math.PI * t);
    return { p: vAdd(middle, vAdd(vScale(half, c), vScale(out, bulge * d))), n: vNorm(vAdd(vScale(up, c), vScale(out, d))) };
  });
}

function addShelf(mesh) {
  const us = [0, .02, .10, .25, .42, .58, .72, .84, .93, .98, 1];
  loft(mesh, linspace(0, LAST_RING, LAST_RING + 1).map(k => closeRing([
    ...us.map(u => shelfFace(u, 1, k)), ...shelfHem(k, 1, 1), ...us.toReversed().map(u => shelfFace(u, -1, k)), ...shelfHem(k, 0, -1),
  ])), { ao: .85, ends: [true, false] });
  // Joint across the edge just ahead of the flare (003, 004, 011).
  const v = .72, p = shelfPlace(1, v), up = shelfUp(1, v), down = vScale(up, -1), out = vNorm(vSub(p, shelfPlace(.97, v)));
  addJoint(mesh, [up, vNorm(vAdd(up, out)), out, vNorm(vAdd(down, out)), down].map(n => ({ p: offset(p, n, SHELF_HALF), n })));
}

// ---- Leg floor ----------------------------------------------------------------------------------------

// Hollow inside the foot of the painted leg, from the shelf out to the leg's skin (011). Each row runs from the shelf's border over a
// point that both ends of the round aim at to the inner edge of the lip, or to the inside of the skin ahead of it.
function addLegFloor(mesh) {
  const inner = curveThrough(lip.filter(row => row[0].p[2] < .33).map(row => row.at(-1).p), 1), onLip = share => inner(share * inner.end);
  // Shelf's border and aim, in mm, then the end.
  const metres = p => p.map(x => x / 1000);
  const rows = [
    [[-950, 948, 302], [-950, 956, 301.3], onLip(.04)], [[-975, 943, 301], [-972, 955, 301], onLip(.36)],
    [[-1000, 938, 300], [-990, 955, 301], onLip(.62)], [[-1050, 928, 296.5], [-1035, 957, 300.5], onLip(1)],
    [[-1105, 916.5, 291.5], [-1090, 958, 303], metres([-1070, 982, 326])], [[-1157, 905, 286.5], [-1152, 952, 306], metres([-1150, 973, 330])],
  ];
  emitLattice(mesh, rows.map(([start, aim, to]) => {
    const from = metres(start), corner = metres(aim);
    return linspace(0, 1, 7).map(t => bezier(from, vLerp(from, corner, 2 / 3), vLerp(to, corner, 2 / 3), to, t));
  }), { zone: ZONE.PAINT, ao: .7, flip: true });
}

function addSideCarbon(mesh) {
  addVane(mesh);
  addShelf(mesh);
  addLegFloor(mesh);
  addMouth(mesh);
}

export { addSideCarbon, insideVane, vaneFront, vaneWidth };
