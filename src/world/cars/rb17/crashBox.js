// Crash structure on the centre line: a carbon box that grows out of the diffuser's keel, a machined shield set in its end,
// the lid above it with the rain light in its undercut, and the red towing strap. Car frame [s aft, w right, h up].
// Outlines from 006 to 009, the profile from 004.
import { ZONE } from '../../carslot.js';
import { clamp, cubicPts, emitLattice, emitRevolve, emitSweep, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vDot, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { floorHeight } from './floorMould.js';
import { bar, plate } from './rearShapes.js';

// Middle of the rain light's lens.
const RAIN_LENS = { s: 2.4910, h: .4346 };

// Plane of the shield's face, leaning back towards the top.
const face = h => 2.4908 + .038 * (h - .3488);

// Arc of radius r in the corner b of the line a, b, c, as `count` points.
function corner(a, b, c, r, count) {
  const u = vNorm(vSub(a, b)), v = vNorm(vSub(c, b)), half = Math.acos(vDot(u, v)) / 2, turn = Math.PI - 2 * half;
  const centre = vAdd(b, vScale(vNorm(vAdd(u, v)), r / Math.sin(half))), reach = r / Math.tan(half);
  const [from, to] = [u, v].map(d => vSub(vAdd(b, vScale(d, reach)), centre));
  return linspace(0, 1, count).map(t => vAdd(centre, vScale(vAdd(vScale(from, Math.sin((1 - t) * turn)), vScale(to, Math.sin(t * turn))), 1 / Math.sin(turn))));
}

// Half of a five-sided outline as [0, w, h]: from the top at `from` over the upper corner and down the side to the knee, then
// inward to the foot on the centre line. `r` holds the radii of the corner, the knee and the foot. The columns of the lattices
// between two outlines join points of the same number.
const TOP_COLUMNS = 4, CORNER_COLUMNS = 8, SIDE_COLUMNS = 3, KNEE_COLUMNS = 5, FLANK_COLUMNS = 4, FOOT_COLUMNS = 6;
const between = (a, b, count) => linspace(0, 1, count + 2).slice(1, -1).map(t => vLerp(a, b, t));
function outline({ from = 0, top, side, knee, foot, r }) {
  const start = [0, from, top], a = [0, side, top], b = [0, side, knee], c = [0, 0, foot], acrossCentre = [0, -side, knee];
  const upper = corner(start, a, b, r[0], CORNER_COLUMNS), lower = corner(a, b, c, r[1], KNEE_COLUMNS), last = corner(b, c, acrossCentre, r[2], 2 * FOOT_COLUMNS - 1).slice(0, FOOT_COLUMNS);
  return [start, ...between(start, upper[0], TOP_COLUMNS - 1), ...upper, ...between(upper.at(-1), lower[0], SIDE_COLUMNS), ...lower, ...between(lower.at(-1), last[0], FLANK_COLUMNS), ...last];
}

// ---- Box --------------------------------------------------------------------------------------------------------------
// Below the diffuser only its keel shows. It starts inside the floor's front panel, comes out through that panel's lower skin and
// carries its keel on, so that the end of the panel stays covered.
// Behind the diffuser's edge the shoulder rises until it meets the lid's walls.
const FRONT = 1.9695;
const KEEL = pchipPts([[FRONT, .1905], [2.000, .2070], [2.037, .2252], [2.100, .2446], [2.165, .2634], [2.262, .2882], [2.362, .3117], [2.4376, .3315], [2.4735, .3390]]);
const KNEE = pchipPts([[FRONT, .2300], [2.000, .2423], [2.060, .2645], [2.130, .2850], [2.200, .3050], [2.330, .3435], [2.400, .3640], [2.4376, .3738], [2.4735, .3812]]);
const HALF = pchipPts([[FRONT, .0628], [2.000, .0645], [2.4735, .0648]]);
const TOP = .4322, BOX_END = 2.4735, FLUSH = 2.444; // full height, reached at FLUSH
// The lid's walls: half their distance, narrowing towards the gearbox.
const LID_WALL = pchipPts([[2.190, .0474], [2.365, .0568], [2.444, .0647], [2.456, .0600]]);
const RIM_END = 2.365, SLOPE = .39; // behind the diffuser's edge the box goes on at this slope
const shoulder = (s, side) => lerp(floorHeight(Math.min(s, RIM_END), side - .002), .366 + SLOPE * (s - RIM_END), sstep5(2.316, 2.393, s));

function boxSection(s) {
  const side = HALF.eval(s), knee = KNEE.eval(s), keel = KEEL.eval(s), late = sstep(2.30, BOX_END, s);
  const r = [lerp(.003, .006, sstep(FLUSH, BOX_END, s)), lerp(.003, .012, late) + .012 * sstep(2.040, FRONT, s), lerp(.004, .037, late)];
  // KEEL is the height of the rounded foot, so the corner lies lower.
  let foot = keel;
  for (let i = 0; i < 6; i++) foot = keel - r[2] * (Math.hypot(side, knee - foot) / side - 1);
  if (s > FLUSH) return outline({ top: TOP, side, knee, foot, r });
  return outline({ from: LID_WALL.eval(s) - .002, top: shoulder(s, side), side, knee, foot, r });
}

function addBox(mesh) {
  const at = s => boxSection(s).map(([, w, h]) => [s, w, h]);
  // A narrow strip of its own joins the front to a line between the skins of the panel, 3 mm higher at the keel and the knee.
  const first = at(FRONT), knee = KNEE.eval(FRONT), inside = first.map(([s, w, h]) => [s - .004, w, h + .003 * clamp((first[0][2] - h) / (first[0][2] - knee), 0, 1)]);
  emitLattice(mesh, [inside, first], { zone: ZONE.CARBON });
  // The lid's walls hide the step up to the full height at FLUSH.
  emitLattice(mesh, [FRONT, 1.978, 1.988, 2.000, 2.018, 2.037, 2.065, 2.100, 2.160, 2.230, 2.310, 2.365, 2.400, FLUSH].map(at), { zone: ZONE.CARBON });
  emitLattice(mesh, [...[FLUSH + 1e-6, 2.460, BOX_END].map(at), edgeRows.at(-1)], { zone: ZONE.CARBON });
  addLidWalls(mesh);
}

// Walls between the box and the lid, with a narrow ledge on top and a wall across their front end.
function addLidWalls(mesh) {
  const rows = [2.190, 2.260, 2.330, 2.400, 2.444, 2.456].map(s => {
    const w = LID_WALL.eval(s), low = Math.min(.425, shoulder(s, HALF.eval(s))) - .002;
    return { ledge: [s, w - .006, TOP], top: [s, w, TOP], foot: [s, w, low] };
  });
  const { top, foot } = rows[0], centre = ([s, , h]) => [s, 0, h];
  emitLattice(mesh, rows.map(({ ledge, top }) => [ledge, top]), { zone: ZONE.CARBON, ao: .7 });
  emitLattice(mesh, rows.map(({ top, foot }) => [top, foot]), { zone: ZONE.CARBON, ao: .8 });
  emitLattice(mesh, [[centre(top), centre(foot)], [top, foot]], { zone: ZONE.CARBON, ao: .7 });
}

// ---- Shield -----------------------------------------------------------------------------------------------------------
// The rim of the pocket and the outer edge of the shield (006, 007, 008, 009). Above, the two bound a flat flange. Along the V a
// bevel falls away from the rim, 9 mm deep at the foot (the profile in 004) and running out up the sides.
const RIM = outline({ top: .4230, side: .0530, knee: .3871, foot: .3402, r: [.012, .018, .026] });
const EDGE = outline({ top: TOP, side: .0648, knee: .3838, foot: .3290, r: [.006, .012, .037] });
const BEVEL = pchipPts([[.340, .0085], [.355, .0070], [.370, .0055], [.382, .0040], [.392, .0015], [.404, 0]]);
const EDGE_ROUND = .0015;

// A row round the bezel at the share of the way from the rim to the edge that `out(j)` gives, sunk by `deep` below the bevel.
const reach = RIM.map((p, j) => vLen(vSub(EDGE[j], p)));
const bezelRow = (out, deep = 0) => RIM.map((p, j) => {
  const [, w, h] = vLerp(p, EDGE[j], out(j));
  return [face(h) - out(j) * BEVEL.eval(Math.min(.404, EDGE[j][2])) - deep, w, h];
});
// The edge is rounded: where that begins, and its rows. The last one ends the box.
const flat = j => 1 - EDGE_ROUND / reach[j];
const edgeRows = linspace(0, Math.PI / 2, 4).map(a => bezelRow(j => 1 - EDGE_ROUND * (1 - Math.sin(a)) / reach[j], EDGE_ROUND * (1 - Math.cos(a))));

// The pocket is a bowl with a stud in the deep corner on either side and a saddle between them. Its depth below the face was
// measured by matching the weave in 006, 007, 008 and 009.
const VALLEY = .4010;                                                          // where the floor meets the upper wall
const saddle = w => .0143 + .0075 * Math.min(1.5, (w / .028) ** 2);            // depth there, by the distance from the centre line
const lowerRim = w => (w < .0172 ? .3750 - Math.sqrt(.026 ** 2 - w * w) : .3402 + .885 * w); // height of the rim along the V
const LIP = .0012;                                                             // a small step inside the rim
const wallSlope = h => lerp(.92, 1.3, sstep(.384, .402, h));                   // of the sides, steeper above the knee
const fromSegment = (p, a, b) => {
  const u = vSub(b, a), v = vSub(p, a);
  return vLen(vSub(v, vScale(u, clamp(vDot(u, v) / vDot(u, u), 0, 1))));
};
const insideRim = (w, h) => Math.min(...RIM.slice(1).map((q, i) => fromSegment([0, w, h], RIM[i], q)));
const wallDepth = (w, h) => LIP + wallSlope(h) * insideRim(w, h);
const ceilingDepth = (w, h) => LIP + (saddle(w) - LIP) * (.4230 - h) / (.4230 - VALLEY);
function floorDepth(w, h) {
  const low = lowerRim(Math.min(w, .05)), step = LIP * sstep(.012, .026, w), up = clamp((h - low) / (VALLEY - low), 0, 2);
  return step + (saddle(w) - step) * up ** lerp(1.4, 1, sstep(0, .024, w));
}
// The smaller of two depths, with a fillet that is k deep where they cross and fades out towards the face.
const filleted = (a, b, k) => {
  const c = 2 * k * clamp(Math.min(a, b) / (4 * k), 0, 1);
  return .5 * (a + b - Math.sqrt((a - b) ** 2 + c * c));
};
function pocket(across, h) {
  const w = Math.abs(across), bowl = filleted(floorDepth(w, h), ceilingDepth(w, h), .0022);
  return filleted(filleted(bowl, wallDepth(w, h), .0011), 2.4 * insideRim(w, h), .0004);
}
const pocketPoint = ([, w, h]) => {
  const e = .0003, at = (w, h) => face(h) - pocket(w, h);
  return { p: [at(w, h), w, h], n: vNorm([1, -(at(w + e, h) - at(w - e, h)) / (2 * e), -(at(w, h + e) - at(w, h - e)) / (2 * e)]) };
};

// The hole for the plug, and the net of the pocket: a band inside the rim, from there down to the valley, and from the valley and
// the band along the V in to the hole.
const HOLE = { h: .3645, r: .0092 };
const BAND = [0, .0005, .0011, .0022, .0040];
function addPocket(mesh) {
  const options = { zone: ZONE.MACHINED, ao: ([s, , h]) => lerp(.95, .6, clamp((face(h) - s) / .018, 0, 1)) };
  const inward = RIM.map((_, j) => {
    if (!j) return [0, 0, -1];
    return j === RIM.length - 1 ? [0, 0, 1] : vNorm(vCross(vSub(RIM[j + 1], RIM[j - 1]), [1, 0, 0]));
  });
  const band = BAND.map(d => RIM.map((p, j) => vAdd(p, vScale(inward[j], d)))), foot = band.at(-1);
  emitLattice(mesh, band.map(row => row.map(pocketPoint)), options);
  // Lines from a to b, as columns of a lattice.
  const net = lines => emitLattice(mesh, lines[0].map((_, i) => lines.map(line => pocketPoint(line[i]))), options);
  const line = (a, b, pieces) => linspace(0, 1, pieces + 1).map(t => vLerp(a, b, t));

  // The crease between the ceiling and the side runs down one of the lines.
  const corner = TOP_COLUMNS - 1 + CORNER_COLUMNS, side = RIM.findIndex(([, w, h]) => w > .05 && h < VALLEY + .002);
  const reach = pchipPts([[0, 0], [TOP_COLUMNS, .024], [corner - 1, .0375], [side, foot[side][1]]]);
  const valley = foot.slice(0, side + 1).map((_, j) => vLerp([0, 0, VALLEY], foot[side], reach.eval(j) / foot[side][1]));
  net(valley.map((p, j) => line(foot[j], p, 7)));

  // One row follows the crease between the floor and the side.
  const border = [...valley, ...foot.slice(side + 1)], centre = [0, 0, HOLE.h], hole = border.map(p => vAdd(centre, vScale(vNorm(vSub(p, centre)), HOLE.r)));
  const onSide = ([, w, h]) => floorDepth(w, h) > wallDepth(w, h);
  net(border.map((p, j) => {
    const crease = vLerp(hole[j], p, linspace(.45, .85, 41).find(t => onSide(vLerp(hole[j], p, t))) ?? .85);
    return [...line(p, crease, 3), ...line(crease, hole[j], 7).slice(1)];
  }));

  const bore = ([, w, h], r, s) => ({ p: [s ?? pocketPoint([0, w, h]).p[0], w * r / HOLE.r, HOLE.h + (h - HOLE.h) * r / HOLE.r], n: [.0045, -w, HOLE.h - h] });
  emitLattice(mesh, [hole.map(q => bore(q, HOLE.r)), hole.map(q => bore(q, .0082, PLUG[0]))], { zone: ZONE.MACHINED, ao: (_, i) => [.7, .35][i] });
}

function addShield(mesh) {
  // The flange catches the light. At the knee it tapers into a narrow line round the pocket, and the bevel below is bare carbon, as
  // dark as the box (006, 007, 008, 009).
  const knee = TOP_COLUMNS + CORNER_COLUMNS + SIDE_COLUMNS, side = row => row.slice(0, knee + 1), low = row => row.slice(knee);
  const rim = bezelRow(() => 0), light = bezelRow(j => flat(j) * lerp(.98, .13, clamp((j - knee) / 3, 0, 1)));
  emitLattice(mesh, [rim, light, ...edgeRows].map(side), { zone: ZONE.MACHINED, ao: .95, flip: true });
  emitLattice(mesh, [rim, light].map(low), { zone: ZONE.MACHINED, ao: .95, flip: true });
  emitLattice(mesh, [light, ...edgeRows].map(low), { zone: ZONE.CARBON, ao: .8, flip: true });
  addPocket(mesh);
  addStuds(mesh);
}

// A stud in each corner of the pocket, aimed inward and a little up, its end 14 mm below the face, and a turned plug in the hole, 4.5 mm
// below the face.
const PLUG = [face(HOLE.h) - .0055, 0, HOLE.h];
function addStuds(mesh) {
  const zone = ZONE.MACHINED;
  const aim = vNorm([1, -.577, .25]), end = [face(.3977) - .0143, .0346, .3977], along = d => vAdd(end, vScale(aim, d));
  bar(mesh, along(-.0140), end, [[0, .0076], [.0134, .0076], [.0140, .0070]], 24, { zone, ends: [false, true] });
  const turned = (rows, zone) => emitRevolve(mesh, PLUG, 's', rows.map(([r, a]) => ({ r, a, sharp: true })), 20, { zone, closedProfile: false });
  turned([[.0085, 0], [.0066, 0]], ZONE.TRIM);
  turned([[.0066, -.0010], [.0066, .0004], [.0061, .0010], [.0050, .0010], [.0048, -.0004]], zone);
  turned([[.0048, -.0004], [.0042, -.0004]], ZONE.TRIM);
  turned([[.0042, -.0004], [.0041, .0006], [0, .0006]], zone);
}

// ---- Lid, lamp and strap ----------------------------------------------------------------------------------------------
// Profile from the front over the top to the tip and back under it to the shield.
const LID = [[2.200, .4420], [2.313, .4434], [2.400, .4448], [2.470, .4455], [2.485, .4451], [2.4935, .4439], [2.4985, .4425], [2.4998, .4414], [2.4992, .4404], [2.4880, .4336], [2.4700, .4334]];

const LID_REAR = 2.4880; // its side ends here, in the tip's undercut
function addLid(mesh) {
  const wide = .0636, r = .0045, half = s => lerp(.0485, wide, clamp((s - 2.200) / .270, 0, 1)); // r: radius of the tip's corners in plan
  const rows = [0, .5, .93, .975, 1].map(v => LID.map(([s, h], j) => {
    const w = v * half(s), round = clamp((w - (wide - r)) / r, 0, 1), back = j > 4 && j < 9 ? r * (1 - Math.sqrt(1 - round * round)) : 0;
    return [s - back, w, h - (v === 1 && j < 7 ? .0010 : 0)];
  }));
  emitLattice(mesh, rows, { zone: ZONE.CARBON, flip: true });
  // Side of the lid, down to the shoulder of the box.
  const top = rows.at(-1).slice(0, 8), foot = top.map(([s, w]) => [Math.min(s, LID_REAR), w, .4336 - .0050 * sstep(LID_REAR, 2.480, s)]);
  emitLattice(mesh, [top, foot], { zone: ZONE.CARBON, flip: true });
  // Gussets that stiffen the front half.
  plate(mesh, [[2.2056, .4380], [2.3134, .4380], [2.3134, .4434], [2.2056, .4620], [2.2056, .4380]], .0486, .0011);
}

// The rain light's lens on the slanted face behind the lid's tip, 114 mm wide: its section as [along the face, out of it], drawn in
// and sunk at the ends.
function addRainLight(mesh) {
  const along = vNorm([.0112, 0, .0068]), out = [along[2], 0, -along[0]], place = (x, w, y) => vAdd([RAIN_LENS.s, w, RAIN_LENS.h], vAdd(vScale(along, x), vScale(out, y)));
  const section = [[-.0021, -.0012], [-.0021, -.0004], [-.0012, 0], [0, .0003], [.0012, 0], [.0021, -.0004], [.0021, -.0012]];
  emitLattice(mesh, [[0, 1, 0], [.0560, 1, 0], [.0572, .4, .0012]].map(([w, k, sunk]) => section.map(([x, y]) => place(x * k, w, y - sunk))), { zone: ZONE.RAINLIGHT, onAxis: true });
}

// The strap hangs out of the keel in a loop, broad side to the rear.
function addStrap(mesh) {
  const loop = [[2.4405, .3400], [2.4415, .3280], [2.4392, .3100], [2.4345, .2965], [2.4240, .2915], [2.4050, .2915], [2.3940, .2955], [2.3895, .3060], [2.3930, .3170], [2.4060, .3290]];
  const [s, h] = [0, 1].map(k => cubicPts(loop.map((p, i) => [i / (loop.length - 1), p[k]])));
  const section = [[-.0046, -.0009], [-.0038, -.0016], [.0038, -.0016], [.0046, -.0009], [.0046, .0009], [.0038, .0016], [-.0038, .0016], [-.0046, .0009]];
  emitSweep(mesh, linspace(0, 1, 19).map(t => [s.eval(t), 0, h.eval(t)]), (_, a) => section[Math.round(a / (Math.PI / 4)) % 8], { zone: ZONE.TOWSTRAP, mirror: false, nSect: 8, refUp: [0, 1, 0] });
}

function addCrashBox(mesh) {
  addBox(mesh);
  addShield(mesh);
  addLid(mesh);
  addRainLight(mesh);
  addStrap(mesh);
}

export { addCrashBox, RAIN_LENS };
