// The pier that carries the nose on the front wing: a blade with an opening at the foot, through which the flap passes. Its front leg
// stands on the main plane, the rear one between the halves of the flap. At the top it opens as a hollow bow, up to the joint with the
// chin. See 001, 002, 003 and 004. Car frame [s aft, w right, h up] in metres; the tables are in mm.
import { bezier, columns, emitLattice, emitRows, lerp, linspace, pchipPts, vAdd, vCross, vLerp, vNorm, vScale, vSub } from './cad.js';
import { addJoint } from './carbonDetails.js';
import { main } from './frontWing.js';
import { panelEdge } from './body.js';
import { border } from './rearShapes.js';
import { ZONE } from '../../carslot.js';

const table = rows => columns(rows.map(([x, ...row]) => [x, ...row.map(y => y / 1000)]), pchipPts);
const evaluate = (curves, x) => curves.map(c => c.eval(x));

// ---- Blade -----------------------------------------------------------------------------------------

// Front edge, rear edge and half width by height.
const BLADE = table([[79, -2549, -2298, 20], [140, -2519, -2267, 19.6], [193, -2500, -2240.5, 19.4], [230, -2490, -2222, 19.4], [262, -2486, -2206, 20.4]]);
const blade = h => evaluate(BLADE, h * 1000);
const NOSE = .031, TAIL = .042, SLOPE = .36, BEND = .010;   // length of the rounded front edge; the tail tapers with this slope after a bend
// Opening at the foot: its top, the rounded corner at the front of it, its two sides as [place at the top, lean], the rounded edges there.
const OPENING = { top: .154, corner: [.016, .014], front: [-2.367, .29], rear: [-2.311, .31], heel: .008, nose: .016 };
const POST_FOOT = .100, FILLET = .011;   // lower end of the rear leg between the halves of the flap, fillet round the foot of the front leg

const rounded = x => Math.sqrt(1 - Math.max(0, 1 - x) ** 2);   // half width of a rounded edge at the share x of its length
// Half width of the blade at a place, without the opening.
function width(s, h) {
  const [front, back, wide] = blade(h), t = Math.max(0, s - back + TAIL), loss = SLOPE * (t < BEND ? t * t / BEND / 2 : t - BEND / 2);
  return (wide - loss) * rounded((s - front) / NOSE) * rounded((back - s) / .006);
}
const side = ([top, lean], h) => top - lean * (OPENING.top - h);
// q runs from the front edge (0) to the rear edge (1), closer at both.
const share = q => (1 - Math.cos(Math.PI * q)) / 2, place = x => Math.acos(1 - 2 * x) / Math.PI;

// Points of the front leg: u from 0 to 1 is the straight part, to 2 the corner of the opening.
function frontLeg(u, q, low) {
  const [run, rise] = OPENING.corner, a = Math.max(0, u - 1) * Math.PI / 2;
  const h = u < 1 ? lerp(low, OPENING.top - rise, u) : OPENING.top - rise * (1 - Math.sin(a));
  const end = side(OPENING.front, h) + run * (1 - Math.cos(a)), s = lerp(blade(h)[0], end, share(q));
  return [s, width(s, h) * rounded((end - s) / OPENING.heel), h];
}
function rearLeg(u, q) {
  const h = lerp(POST_FOOT, OPENING.top, u), start = side(OPENING.rear, h), s = lerp(start, blade(h)[1], share(q));
  return [s, width(s, h) * rounded((s - start) / OPENING.nose), h];
}

// ---- Bow -------------------------------------------------------------------------------------------

// Edge of the opening in the chin, with the place q of each of its points.
function chinOpening() {
  const lip = panelEdge('chin', 'keelSeat'), start = lip[0].p[0], length = lip.at(-1).p[0] - start;
  const qs = lip.map(({ p }) => place((p[0] - start) / length)), curves = [0, 1, 2].map(k => pchipPts(lip.map((f, i) => [qs[i], f.p[k]])));
  return { qs, at: q => evaluate(curves, q) };
}

// Handles of the curves from the blade to the chin by q, as shares of the way: rise of the first, place and height of the second.
// The front is a hollow trumpet; towards the rear the bow fills out to the belly of the monocoque.
const HANDLES = columns([[0, .38, .40, .56], [.2, .45, .18, .88], [.4, .36, .22, .68], [.5, .35, .37, .56], [.6, .41, .84, .39], [1, .40, .80, .40]], pchipPts);

// The two joints across the bow as 001 and 002 show them from ahead, height by w: the edge of the chin's moulding, and below it the one
// of the nose box. Each with the place [u, q] where it crosses the centre line, and how far out it can be seen.
const JOINTS = [
  { height: w => .3055 + 6.2 * w * w, start: [1.53, 0], out: .067 },
  { height: w => .2776 + .42 * Math.hypot(w, .025), start: [1.34, 0], out: .108 },
];
// The place [u, q] on a skin where two of its coordinates (0 to 2 for s, w, h) have the given values, by Newton's method from a place nearby.
function placeWith(at, [i, j], goal, [u, q]) {
  const d = 1e-4;
  for (let k = 0; k < 8; k++) {
    const p = at(u, q), pu = vSub(at(u + d, q), p), pq = vSub(at(u, q + d), p), di = (goal[0] - p[i]) * d, dj = (goal[1] - p[j]) * d, det = pu[i] * pq[j] - pu[j] * pq[i];
    u += (di * pq[j] - dj * pq[i]) / det;
    q = Math.max(0, q + (pu[i] * dj - pu[j] * di) / det);
  }
  return [u, q];
}

// Points of the blade above the opening (u to 1) and of the bow (to 2), which ends on the `lip` of the chin.
const neck = lip => (u, q) => {
  const x = share(q), top = .265 - .030 * x, ring = h => { const [front, back] = blade(h), s = lerp(front, back, x); return [s, width(s, h), h]; };
  if (u <= 1) return ring(lerp(OPENING.top, top, u));
  const a = ring(top), p = lip.at(q), [first, out, rise] = evaluate(HANDLES, q), up = p[2] - top, [s, w] = vLerp(a, p, out);
  return bezier(a, vAdd(a, vScale(vSub(a, ring(top - .001)), first * up / .001)), [s, w, top + rise * up], p, u - 1);
};

// The bow across the car at station s: its half width there, and its height at w with the slope towards the rear.
function bowAcross(s) {
  const lip = chinOpening(), at = neck(lip);
  let q = border(q => lip.at(q)[0] < s, 0, 1), u = 2;
  const half = lip.at(q)[1];
  // From the chin inwards, each place from the one before.
  const track = [...linspace(half, .035, 40).map(w => {
    [u, q] = placeWith(at, [0, 1], [s, w], [u, q]);
    const [, , h] = at(u, q), behind = at(...placeWith(at, [0, 1], [s + .002, w], [u, q]));
    return [w, h, (behind[2] - h) / .002];
  })].reverse();
  const [height, slope] = columns(track, pchipPts);
  return { half, height, slope };
}

// ---- Mesh ------------------------------------------------------------------------------------------

// Frames of a skin at(u, q). On the centre line the normal stays in the car's middle plane.
const framed = (at, uMax) => (u, q) => {
  const d = 1e-3, over = vSub(at(Math.min(uMax, u + d), q), at(Math.max(0, u - d), q)), along = vSub(at(u, Math.min(1, q + d)), at(u, Math.max(0, q - d)));
  const n = vNorm(vCross(over, along));
  if (q === 0 || q === 1) n[1] = 0;
  return { p: at(u, q), n };
};
const LEG = [0, .08, .16, .25, .36, .5, .75, .86, .94, 1], POST = [0, .1, .2, .32, .5, .7, .88, 1];
const AROUND = [...linspace(0, .66, 23), .72, .78, .84, .9, .95, 1];
const COVERED = [1.3, .72];   // above the first and behind the second place the bow lies inside the monocoque

function addNoseKeel(mesh) {
  const lip = chinOpening(), wing = pchipPts(linspace(-2.57, -2.365, 9).map(s => [s, main.over(s, .012).p[2] - .0005]));
  const outward = q => {
    const [s, w] = vSub(frontLeg(0, Math.min(1, q + 1e-3), .1), frontLeg(0, Math.max(0, q - 1e-3), .1));
    return vNorm([-w, q % 1 ? s : 0, 0]);
  };
  // u: to 1 the fillet of the foot, to 3 the leg.
  const foot = framed((u, q) => {
    const stand = wing.eval(frontLeg(0, q, .09)[0]) + FILLET;
    if (u >= 1) return frontLeg(u - 1, q, stand);
    const a = u * Math.PI / 2, leg = frontLeg(0, q, stand), p = vAdd(leg, vScale(outward(q), FILLET * (1 - Math.sin(a))));
    return [p[0], p[1], stand - FILLET * Math.cos(a) + wing.eval(p[0]) - wing.eval(leg[0])];
  }, 3);
  const post = framed(rearLeg, 1), bow = framed(neck(lip), 2);

  const legRow = LEG.map(q => foot(3, q)), postRow = POST.map(q => post(1, q)), under = [...legRow, ...postRow].map(({ p }) => p);
  const [front, back] = blade(OPENING.top), seats = under.map(([s]) => place(Math.min(1, Math.max(0, (s - front) / (back - front)))));
  const carbon = ao => ({ zone: ZONE.CARBON, ao });
  emitRows(mesh, { frame: foot }, [0, .25, .5, .75, 1, 1.5, 2, 2.3, 2.6, 3], () => LEG, carbon(() => .9));
  emitRows(mesh, { frame: post }, [0, 1], () => POST, carbon(() => .8));
  mesh.mirrored(() => mesh.fan([post(0, .5).p[0], 0, POST_FOOT], POST.map(q => post(0, q).p).reverse(), [0, 0, -1], ZONE.CARBON, .5));
  emitRows(mesh, { frame: bow }, [0, .35, .7, ...linspace(1, 2, 17)], u => (u === 0 ? seats : (u === 2 ? lip.qs : AROUND).filter(q => u < COVERED[0] || q <= COVERED[1])), carbon(u => lerp(.9, .6, Math.max(0, u - 1))));
  // Upper side of the opening, from the round edges of the legs to the full width of the blade.
  emitLattice(mesh, under.map(p => [p, [p[0], width(p[0], p[2]), p[2]]].map(q => ({ p: q, n: [0, 0, -1] }))), carbon(.5));
  addJoint(mesh, LEG.map(q => foot(1.02, q)));
  for (const { height, start, out } of JOINTS) {
    let uq = start;
    addJoint(mesh, linspace(0, out, 14).map(w => bow(...(uq = placeWith(neck(lip), [1, 2], [w, height(w)], uq)))));
  }
}

export { addNoseKeel, bowAcross };
