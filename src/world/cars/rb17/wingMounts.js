// What carries the rear wing: two swan necks on the tail deck with the flap's hinges, two fins on the rear fenders, a stay to
// each fender, and the lamp beams between the diffuser and the end plates. Car frame [s aft, w right, h up].
import { ZONE } from '../../carslot.js';
import { panelEdges, panelHeight, panelSurface } from './body.js';
import { bezier, clamp, columns, cubicPts, emitLattice, lerp, linspace, pchipPts, sstep, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { section } from './floorMould.js';
import { ghEvalAtSW } from './greenhouse.js';
import { GH_S1, PKG } from './package.js';
import { CREASE, bar, border, heading, loft, plate, screw, sheet, strut } from './rearShapes.js';
import { creaseEdge } from './spine.js';

// ---- Lamp beam --------------------------------------------------------------------------------------------------------
// Axis of the red light guide by distance from the car's centre.
const lightBar = w => [2.2921 + .111 * (w - .710), w, .3352 + .188 * (w - .710)];

// The beam is a foil with a blunt tail, and the light's cover is that tail: it wraps from the top skin round the back to the
// underside. The section was measured in photos 006 to 009, straightened along the light. Its lines are [ahead of the light's
// axis, up, up where the line meets the vane] in mm at w = .85, from the cover's lower edge forward, round the nose and back
// to its upper edge.
const BRIM = [31.2, 6.3, 29], SILL = [14, -11.1, -36];
const BODY = [
  SILL, [29.1, -16.8, -38], [44.2, -21.6, -39], [71.4, -27.3, -41], [94.6, -33.1, -43], [121.7, -39.5, -45], [152, -45.9, -47],
  [162, -43.3], [168, -37.2], [169.1, -29], [165.5, -20.9], [160.5, -17.1],
  [155, -15], [139.9, -10.9, -6], [119.7, -5.6, 3], [99.6, -1.5, 12], [79.5, 1.8, 20], [59.3, 4.9, 26], BRIM,
];
// Beyond the light the tail is solid. Its upper edge sweeps up into the tail of the vane, its lower one down. A fourth number
// is the point of the vane's section where the line ends, counted from the last. TAIL_FACES: the face that each line is
// shaded with, the one before it (-1), after it (1) or both.
const TAIL = [
  BRIM, [16.5, 4.2, 27], [2.9, 2.3, 24, -3], [1.2, 1.2, 24, -2], [.9, -.9, 24, -1],
  [1.3, -2.2, 9, -1], [1.9, -3.9, -6, -1], [2.5, -5.8, -30, -1], [3.4, -6.8, -30, -3], SILL,
];
const TAIL_FACES = [0, 0, -1, 0, 1, 0, 0, -1, 1, 0];
const guideEnd = ahead => 1.002 - .23 * ahead; // the slanted plane where the light ends, the solid tail begins and the beam starts to flare

// Width of the diffuser's outer wall at (s, h).
function tunnelWall(s, h) {
  const at = section(s);
  return at(border(q => at(q).p[2] > h, 8, 11)).p[1];
}

// Fraction of a vane's chord at (s, h).
function chordAt(vane, s, h) {
  const [nose, tail] = [0, 1].map(x => vane.inside(x, h)[0]);
  return (s - nose) / (tail - nose);
}

// Point q of a line of the beam: straight from the tunnel at 0 to guideEnd at 1, then in a curve that ends along the vane at 2.
function beamLine({ front, rear }, [ahead, up, meets = up, corner]) {
  const start = guideEnd(ahead / 1000), rise = (meets - up) / 1000, vane = ahead > 153 ? front : rear;
  const at = w => vAdd(lightBar(w), [-ahead / 1000 * (1 + .15 * (w - .85)), 0, up / 1000]);
  // End on the vane, a little below its skin, of a line that comes from p and climbs by z.
  const onVane = ([s0, , h0], z) => {
    const s = s0 + .3 * z, h = h0 + z;
    if (corner) return rear.around(h).at(corner);
    const x = clamp(chordAt(vane, s, h), 0, 1), n = vane.insideNormal(x, h);
    return { p: vSub(vane.inside(x, h), vScale(n, .001)), n };
  };
  let inner = .69, outer = 1.02;
  for (let i = 0; i < 6; i++) {
    const [s, , h] = at(inner);
    inner = tunnelWall(s, h);
    outer = onVane(at(outer), 0).p[1];
  }
  const from = at(start), knee = onVane(at(outer), 0).p, end = onVane(at(outer), rise), pull = .55 * Math.min(1, Math.abs(rise) / (outer - start));
  return q => {
    if (q <= 1) return { p: at(lerp(inner, start, q)) };
    if (q === 2) return rise ? end : { p: end.p };
    return { p: bezier(from, at(lerp(start, outer, .55)), vLerp(end.p, knee, pull), end.p, q - 1) };
  };
}

// Skin through neighbouring lines. The first and the last one only guide the shading; `faces` as in TAIL_FACES.
function addBeamSkin(mesh, stations, lines, faces = lines.map(() => 0)) {
  emitLattice(mesh, stations.map(q => lines.slice(1, -1).map((at, j) => {
    const { p, n } = at(q), along = vSub(at(Math.min(q + .01, 2)).p, at(q - .01).p);
    const before = faces[j] < 1 && lines[j]?.(q).p, after = faces[j] > -1 && lines[j + 2]?.(q).p;
    return { p, n: n ?? vNorm(vCross(heading(before, p, after), along)) };
  })), { zone: ZONE.CARBON });
}

function addLampBeam(mesh, vanes) {
  const [body, tail] = [BODY, TAIL].map(lines => lines.map(line => beamLine(vanes, line)));
  const flare = [1, 1.2, 1.4, 1.6, 1.8, 2];
  addBeamSkin(mesh, [0, ...flare], [tail.at(-2), ...body, tail[1]]);
  addBeamSkin(mesh, flare, [body.at(-2), ...tail, body[1]], TAIL_FACES);
  addSlotWeb(mesh, vanes);
}

// The beam closes the slot between the two vanes over a short height with a thin web, from inside the front vane's round tail
// to inside the rear one's nose. Below it the slot ends in a round corner.
function addSlotWeb(mesh, { front, rear }) {
  const top = .3755, low = .3405, r = .0175, half = .0011;
  const across = (h, u) => vLerp(vAdd(front.inside(1, h), [-.0008, half, 0]), vAdd(rear.inside(0, h), [.0030, -.0003, 0]), u), wide = vLen(vSub(across(low, 1), across(low, 0)));
  const corner = linspace(0, Math.PI / 2, 5).map(q => [r / wide * (1 - Math.cos(q)), low - r * (1 - Math.sin(q))]);
  const fillet = pchipPts([[0, .005], [.1, .0015], [.3, 0], [.72, 0], [.92, .0015], [1, .005]]), ends = [...corner, [1, low]];
  sheet(mesh, [ends.map(([u]) => across(top + fillet.eval(u), u)), ends.map(([u, h]) => across(h, u))], { half, open: (i, j, k) => i === k });
}

// Section of the light's cover, [ahead, up] in mm: one piece from the top skin round the back to the underside, a little proud of
// the carbon. The dark lines in the photos are the lamp's inside showing through it.
const COVER = [[18, 4.4], [17.4, 4.9], [10, 4], [4, 3.5], [1.9, 2.9], [.4, 1.7], [-.4, .1], [-.5, -1.6], [0, -3.2], [1, -4.6], [2.6, -5.9], [4.6, -7.2], [13.4, -11.4], [14, -11.1]];
const onSection = (w, [ahead, up], aft = 0) => vAdd(lightBar(w), [aft - ahead / 1000 * (1 + .15 * (w - .85)), 0, up / 1000]);

// Skin over a line of the section between stations; each gives the point where the line's point q lies.
function addTailSkin(mesh, line, stations, zone) {
  const rows = stations.map(at => line.map(at));
  emitLattice(mesh, rows.map((row, i) => row.map((p, j) => {
    const along = heading(rows[i - 1]?.[j], p, rows[i + 1]?.[j]);
    return { p, n: vNorm(vCross(heading(row[j - 1], p, row[j + 1]), along)) };
  })), { zone });
}

// The light ends in dark caps of its own section (008: the light line along the tail runs on over them), and beyond a fine gap
// the carbon goes on. Both ends are cut at a slant.
const LIGHT = { inner: ([ahead]) => .7110 + .00029 * ahead, outer: ([ahead]) => guideEnd(ahead / 1000) - .0082, cap: .0076, gap: .0006 };
function addLamps(mesh) {
  const { inner, outer, cap, gap } = LIGHT, between = (from, to) => [from, to].map(side => q => onSection(side(q), q));
  addTailSkin(mesh, COVER, between(inner, outer), ZONE.TAILLIGHT);
  addTailSkin(mesh, [[31.2, 6.3], [18, 4.4]], between(q => inner(q) - cap - gap, ([ahead]) => guideEnd(ahead / 1000)), ZONE.CARBON);
  addTailSkin(mesh, COVER, between(outer, q => outer(q) + cap), ZONE.TRIM);
  addTailSkin(mesh, COVER, between(q => inner(q) - cap, inner), ZONE.TRIM);
  // The gaps: a step down, and a floor that runs on inside the tail.
  const sunk = ([ahead, up]) => [lerp(ahead, 14, .3), lerp(up, -1, .3)];
  const step = (w, out) => [q => onSection(w(q), q), q => onSection(w(q), sunk(q)), q => onSection(w(q) + out * (gap + .0010), sunk(q))];
  addTailSkin(mesh, COVER, step(q => outer(q) + cap, 1), ZONE.TRIM);
  addTailSkin(mesh, COVER, step(q => inner(q) - cap, -1).reverse(), ZONE.TRIM);
  addInnerTail(mesh, q => inner(q) - cap - gap);
}

// Inboard the tail sweeps aft into the diffuser's outer wall. Its blunt back is bright there (006 to 009).
const SWEEP = .009, INNER_TAIL = [
  { zone: ZONE.CARBON, line: [[31.2, 6.3], [16.5, 4.2], [2.9, 2.3]] },
  { zone: ZONE.MACHINED, line: [[2.9, 2.3], [1.4, 1.5], [.9, -.9], [1.4, -3.4], [2.5, -5.8], [3.4, -6.8]] },
  { zone: ZONE.CARBON, line: [[3.4, -6.8], [14, -11.1]] },
];
function addInnerTail(mesh, side) {
  const onWall = q => {
    let w = .69;
    for (let i = 0; i < 6; i++) {
      const [s, , h] = onSection(w, q, SWEEP);
      w = tunnelWall(s, h);
    }
    return w;
  };
  const stations = linspace(0, 1, 5).map(t => q => onSection(lerp(onWall(q), side(q), t), q, SWEEP * (1 - t) ** 2));
  for (const { line, zone } of INNER_TAIL) addTailSkin(mesh, line, stations, zone);
}

// ---- Swan necks and hinges --------------------------------------------------------------------------------------------
// The neck grows out of the tail deck, passes between the ends of the front foil and ends in a fork, where the flap hangs by a
// lug on a short pin. At the deck's edge its foot is cut off flat, and the cut shows the fillets on both sides (006, 007, 008
// and 009 agree on it to 1 mm). Its faces are chamfered over the last 17 mm. Rear edge and chamfer from 006 and 007, the slope
// of the crest from its outline against the painted fender in 007, the front of the foot from 005 and 013.
const NECK = { nose: 1.9580, deckEnd: 2.2365, tip: 2.3345, chamfer: .017 };
// The foot's outline as [distance behind the nose, inboard edge, outboard edge].
const NECK_FOOT = [[0, .1310, .1310], [.0063, .1240, .1420], [.0187, .1165, .1494], [.0335, .1110, .1536], [.0520, .1075, .1575], [.0770, .1055, .1595],
  [.1420, .1045, .1600], [.2220, .1040, .1590], [.2758, .1030, .1575]];
const NECK_REAR = [[.602, 2.2350], [.611, 2.2390], [.623, 2.2462], [.637, 2.2567], [.650, 2.2693], [.664, 2.2861], [.678, 2.3051],
  [.690, 2.3225], [.697, 2.3300], [.7015, 2.3345], [.746, 2.3345]];
// Middle and half thickness by height: ahead of the chamfer, and at the rear edge.
const NECK_BODY = columns([[.600, .1348, .0097], [.690, .1334, .0094], [.708, .1320, .0110], [.746, .1320, .0110]], pchipPts);
const NECK_EDGE = columns([[.600, .1333, .0030], [.625, .1322, .0034], [.650, .1312, .0040], [.697, .1312, .0052], [.746, .1320, .0062]], pchipPts);
const across = (lines, h) => lines.map(line => line.eval(h));
// The pin (006, 007, 009) and the slot of the fork round it, which widens towards the top.
const HINGE = { s: 2.3270, w: .1322, h: .7087 }, SLOT = { front: 2.2985, floor: .7015 };
const NECK_CREST = [[1.966, .6437], [1.975, .6472], [1.985, .6535], [2.000, .6660], [2.020, .6843], [2.043, .7040], [2.0615, .7178], [2.080, .7313],
  [2.095, .7388], [2.110, .7422], [2.130, .7437], [2.160, .7445], [2.266, .7455], [2.290, .7455], [2.2950, .7450], [2.2962, .7400], [2.2972, .7300], [SLOT.front, .7180],
  [2.3005, .7045], [2.304, SLOT.floor], [NECK.tip, SLOT.floor]];

function addInnerPylon(mesh, flap) {
  const { nose, deckEnd, tip, chamfer } = NECK, deck = (s, w) => ghEvalAtSW(Math.min(s, GH_S1), w);
  // The foot's outline is a parabola at the nose, so its width follows the root of the distance behind it.
  const [inner, outer] = [1, 2].map(k => cubicPts(NECK_FOOT.map(row => [Math.sqrt(row[0]), row[k]])));
  const rear = pchipPts([[deck(deckEnd, .1333).h, deckEnd], ...NECK_REAR]), crest = pchipPts([[nose, deck(nose, .130).h], ...NECK_CREST]);
  strut(mesh, {
    nose, heel: deckEnd, tip, skin: deck, rise: .029, lip: .0003, rear, crest,
    crown: s => lerp(1, .0010, sstep(2.294, 2.300, s)),
    // Inboard it reaches the shut line of the engine cover and stops beside it.
    foot(s) {
      const root = Math.sqrt(Math.max(0, s - nose));
      return [Math.max(inner.eval(root), creaseEdge(s) + .0003), outer.eval(root)];
    },
    // Its faces fall away from a ridge that starts narrow, and reach their full distance 30 mm below it.
    blade(h, s) {
      const [bodyAt, body] = across(NECK_BODY, h), [edgeAt, edge] = across(NECK_EDGE, h), ridge = lerp(.0030, .0060, sstep(1.975, 2.065, s));
      const ahead = clamp((rear.eval(h) - s) / chamfer, 0, 1), below = clamp((crest.eval(Math.min(s, 2.286)) - h) / .030, 0, 1);
      return [lerp(edgeAt, bodyAt, ahead), lerp(ridge, lerp(edge, body, ahead), below * (2 - below))];
    },
    corner: .0012, base: .0018, sag: .0003,
  });
  // Screws beside the shut line, in the outboard fillet and through the outboard face.
  const { h, n } = deck(2.2093, .1084);
  screw(mesh, [2.2093, .1084, h + .0010], vNorm(n), .0042);
  screw(mesh, [2.2160, .1458, .6073], vNorm([.10, .96, .26]), .0030);
  screw(mesh, [2.2515, .1436, .6610], [0, 1, 0], .0042);
  addHinge(mesh);
  addHorn(mesh, flap);
}

// The two arms of the fork and the flap's lug between them. The arms are round about the pin, since the flap's nose dips past
// them when it opens as an air brake; on the outside they carry on the neck's faces and their chamfer.
function addHinge(mesh) {
  const { s, w, h } = HINGE, front = SLOT.front, round = (a, r) => [s + r * Math.cos(a), h + r * Math.sin(a)];
  for (const side of [-1, 1]) {
    const top = .0092 - .0012 * side; // the flap's underside falls towards the outside
    const arm = [[front - .006, .694], [2.3225, .694], [2.3300, .7005], ...linspace(-.6, 2.5, 8).map(a => round(a, lerp(.0080, top, sstep(.3, 1.5, a)))), [front + .004, .7065], [front - .006, .7065]];
    const wall = arm.map(([s, z]) => [s, w + side * lerp(.0042, .0062, sstep(SLOT.floor, .710, z)), z]);
    const flank = arm.map(([s, z]) => {
      const low = z - .4 * Math.max(0, z - h), [middle, half] = across(NECK_BODY, low);
      return [front + (s - front) * (s > front ? .52 : 1), middle + side * (half + .0003), low];
    });
    loft(mesh, [wall, flank].map(ring => [...ring, ring[0]]), { crease: CREASE });
  }
  // The lug's outline runs up both of its sides from the lowest point, so that its faces are laid as level rungs.
  const right = [...linspace(-Math.PI / 2, 0, 4).slice(1).map(a => round(a, .0046)), [2.3330, .7150], [2.3385, .7235]];
  const lug = [round(-Math.PI / 2, .0046), ...right, [2.3180, .7235], [2.3215, .7150], ...right.slice(0, 3).reverse().map(([x, z]) => [2 * s - x, z])];
  plate(mesh, [...lug, lug[0]], w, .0016, { zone: ZONE.MACHINED, part: PKG.PART.REAR_FLAP, ends: [true, true] });
  const end = [[0, .0014], [.0005, .0020]], length = .0112;
  bar(mesh, [s, w - length / 2, h], [s, w + length / 2, h], [...end, ...end.toReversed().map(([t, r]) => [length - t, r])], 10, { zone: ZONE.MACHINED });
}

// Behind the fork the neck's ridge goes on over the flap as a horn, held by two bolts (005, 008; 004 shows the ridge level across
// the seam). Rows of [station, half width at the ridge and at the base, height of the ridge]; from the flap's nose on that height is
// counted from the flap's skin.
const HORN = {
  w: .1325, underside: .7222, ahead: [[2.2966, .0058, .0104, .7455], [2.3030, .0056, .0104, .7455], [2.3100, .0051, .0104, .7455]],
  onFlap: [[2.3160, .0046, .0104, .0127], [2.3225, .0040, .0094, .0066], [2.3290, .0035, .0080, .0043], [2.3380, .0027, .0056, .0032], [2.3470, .0018, .0035, .0024], [2.3555, .0010, .0016, .0013]],
  bolts: { s: 2.3545, apart: .0130, r: .0050 },
};
function addHorn(mesh, flap) {
  const part = PKG.PART.REAR_FLAP, { w: middle, underside, ahead, bolts } = HORN;
  // Upper skin of the flap at the width w, by station, from the points of its section between the nose and the tail.
  const skinAt = w => {
    const section = flap.cut(w, p => w - p[1]), upper = section.slice(3, (section.length - 1) / 2).reverse();
    const lines = columns(upper.map(({ p, n }) => [p[0], p[2], ...n]), pchipPts);
    return s => { const [h, ...n] = across(lines, s); return { p: [s, w, h], n: vNorm(n) }; };
  };
  const onSkin = skinAt(middle), onFlap = HORN.onFlap.map(([s, ridge, base, rise]) => {
    const h = onSkin(s).p[2];
    return [s, ridge, base, h + rise, h - .0015];
  });
  loft(mesh, [...ahead.map(row => [...row, underside]), ...onFlap].map(([s, ridge, base, top, low]) => {
    // The ridge is round, like the neck's.
    const side = [[base, low], [lerp(base, ridge, .6), lerp(low, top, .5)], ...linspace(0, Math.PI / 2, 4).map(a => [ridge * Math.cos(a), top - ridge * (1 - Math.sin(a))])];
    const ring = [...side, ...side.slice(0, -1).reverse().map(([w, h]) => [-w, h])];
    return [...ring, ring[0]].map(([w, h]) => [s, middle + w, h]);
  }), { crease: CREASE, part });
  for (const side of [-1, 1]) {
    const { p, n } = skinAt(middle + side * bolts.apart)(bolts.s);
    screw(mesh, p, n, bolts.r, part);
  }
}

// ---- Fender fins ------------------------------------------------------------------------------------------------------
// A thin pad on the fender, its outline as traced in 005: [station, w] of either side from the nose to the heel. The lines go by
// the angle round the outline.
const PAD = { nose: 2.0665, heel: 2.1802, thick: .0021 };
const angleOnPad = (s, from = PAD.nose) => Math.acos(clamp(1 - 2 * (s - from) / (PAD.heel - from), -1, 1));
const PAD_SIDES = [
  [[PAD.nose, .7915], [2.0713, .7795], [2.0820, .7726], [2.0952, .7705], [2.1120, .7722], [2.1324, .7779], [2.1550, .7895], [2.1700, .8010], [PAD.heel, .8146]],
  [[PAD.nose, .7915], [2.0706, .8041], [2.0819, .8161], [2.0970, .8246], [2.1140, .8302], [2.1324, .8321], [2.1536, .8291], [2.1700, .8235], [PAD.heel, .8146]],
].map(rows => cubicPts(rows.map(([s, w]) => [angleOnPad(s), w])));

// Upper side of the pad.
function onPad(s, w) {
  const at = (s, w) => panelHeight('clam', s, w), e = .001;
  return { h: at(s, w) + PAD.thick, n: vNorm([(at(s - e, w) - at(s + e, w)) / (2 * e), (at(s, w - e) - at(s, w + e)) / (2 * e), 1]) };
}

function addPad(mesh) {
  const rows = linspace(0, Math.PI, 27).map(a => {
    const s = lerp(PAD.nose, PAD.heel, (1 - Math.cos(a)) / 2), [inner, outer] = across(PAD_SIDES, a);
    return linspace(inner, outer, 5).map(w => { const { h, n } = onPad(s, w); return { p: [s, w, h], n }; });
  });
  emitLattice(mesh, rows, { zone: ZONE.CARBON });
  const rim = [...rows.map(row => row[0].p), ...rows.toReversed().map(row => row.at(-1).p)].filter((p, i, all) => !i || vLen(vSub(p, all[i - 1])) > 1e-6);
  loft(mesh, [0, PAD.thick + .0005].map(z => rim.map(([s, w, h]) => [s, w, h - z])), { ends: [false, false] });
}

// The blade rises 14 mm behind the pad's nose, on the middle two thirds of it (013). Its ridge is narrow, and its flanks spread
// for 20 mm below it (007); towards the rear it gets thinner. Crest from 004 and 008.
const FIN = { nose: PAD.nose + .014, tip: 2.3210 };
const FIN_MIDDLE = cubicPts([[PAD.nose, .7915], [2.0942, .7952], [2.1265, .8023], [2.1608, .8099], [2.1835, .8152], [2.2201, .8243], [2.2619, .8345], [2.3290, .8520]]);
const FIN_CREST = pchipPts([[FIN.nose, .6806], [2.0855, .6821], [2.0920, .6853], [2.1040, .6932], [2.1178, .7025], [2.1347, .7117], [2.1490, .7172], [2.1610, .7201],
  [2.2201, .7225], [2.3130, .7240], [FIN.tip, .7180]]);
const FIN_REAR = [[.6420, 2.1850], [.6662, 2.1925], [.6750, 2.2050], [.6800, 2.2620], [.7010, 2.2790], [.7080, 2.2900], [.7180, FIN.tip]];

function addOuterSupport(mesh) {
  addPad(mesh);
  strut(mesh, {
    ...FIN, heel: PAD.heel, skin: onPad, crest: FIN_CREST, rise: .018, sag: .00022,
    rear: pchipPts([[onPad(PAD.heel, .8146).h, PAD.heel], ...FIN_REAR]),
    foot(s) {
      const [a, b] = across(PAD_SIDES, angleOnPad(s)), [inner, outer] = across(PAD_SIDES, angleOnPad(s, FIN.nose)), half = .33 * (outer - inner);
      return [(a + b) / 2 - half, (a + b) / 2 + half];
    },
    blade(h, s) {
      const below = clamp((FIN_CREST.eval(s) - h) / .020, 0, 1);
      return [FIN_MIDDLE.eval(s), lerp(.0045, .0100, below * (2 - below)) * lerp(1, .36, sstep(2.246, 2.317, s))];
    },
  });
}

// ---- Stays ------------------------------------------------------------------------------------------------------------
// Tail of the fender at the stay: its edge by height, and the width of its flank at (s, h).
function fenderTail() {
  const fender = panelSurface('fenderR'), hem = panelEdges('fenderR', 'tailHem').flat()
    .map(({ u, v, p }) => [p[2], u, v]).filter(([h]) => h > .42 && h < .53).sort((a, b) => a[0] - b[0]);
  const hemAt = columns(hem, pchipPts);
  const flank = (s, h) => {
    let [u, v] = across(hemAt, h);
    for (let k = 0; k < 3; k++) {
      const { p, su, sv } = fender.frame(u, v), ds = s - p[0], dh = h - p[2], det = su[0] * sv[2] - su[2] * sv[0];
      u += (ds * sv[2] - dh * sv[0]) / det;
      v += (dh * su[0] - ds * su[2]) / det;
    }
    return fender.frame(u, v).p[1];
  };
  return { flank, edge: h => fender.frame(...across(hemAt, h)).p[0] };
}

// A thin black plate with round corners that seats one end of the stay, between the stations `from` and `to`, sunk into the
// skin and `proud` of it on the side given by `out`. `wrap` is how far it turns in round the edge at `to`.
function addSeat(mesh, skin, { from, to, out, proud, wrap = 0 }) {
  const half = .0012, radius = .0070, straight = .0080; // `straight`: half the height of its ends
  const levels = linspace(0, Math.PI / 2, 4).flatMap(q => [-1, 1].map(end => [end * (straight + radius * Math.sin(q)), half + radius * (1 - Math.cos(q))])).sort((a, b) => a[0] - b[0]);
  sheet(mesh, levels.map(([z, inset]) => {
    const h = STAY_H + z, ends = [from(h) + inset, to(h) - (wrap ? 0 : inset)], [a, b] = out > 0 ? ends : ends.reverse();
    const row = [0, .5, 1].map(t => { const s = lerp(a, b, t); return [s, skin(s, h) + out * (proud - half), h]; });
    return wrap ? [...row, vSub(row[2], [0, wrap, 0])] : row;
  }), { half, hidden: (i, j, upper) => !upper, zone: ZONE.TRIM });
}

// A flat blade, 25 by 5.5 mm, from the fore vane to the tail of the fender.
const STAY_H = .4775;
function addStay(mesh, { front }) {
  const { flank, edge } = fenderTail(), vane = (s, h) => front.inside(chordAt(front, s, h), h)[1];
  addSeat(mesh, flank, { from: () => 2.0785, to: h => edge(h) + .0020, out: 1, proud: .0014, wrap: .0060 });
  addSeat(mesh, vane, { from: h => 2.1115 + .2 * (h - STAY_H), to: h => 2.1388 + .2 * (h - STAY_H), out: -1, proud: .0017 });

  // Rings along the stay, a little thicker at both ends. x runs across it from the front edge.
  const onFender = x => lerp(2.0935, 2.1163, x), onVane = x => lerp(2.1122, 2.1378, x);
  loft(mesh, [0, .1, .5, .9, 1].map(q => {
    const thick = .00275 * (1 + .3 * (2 * q - 1) ** 6);
    return linspace(0, 2 * Math.PI, 13).map(a => {
      const x = .5 - .5 * Math.cos(a), h = STAY_H + thick * Math.sin(a);
      return [lerp(onFender(x), onVane(x), q), lerp(flank(onFender(x), h), vane(onVane(x), h), q), h];
    });
  }), { ends: [false, false] });
}

function addWingMounts(mesh, vanes) {
  addLampBeam(mesh, vanes);
  addLamps(mesh);
  addInnerPylon(mesh, vanes.rear);
  addOuterSupport(mesh);
  addStay(mesh, vanes);
}

export { addWingMounts, lightBar, HINGE };
