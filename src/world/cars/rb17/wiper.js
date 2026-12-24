// The wiper on the centre line of the windscreen: the table of its sweep and its parts as they lie parked (002, 003, 004, 005, 012).
// The blade has a rigid arm, a knuckle above the rubber and a flexible backing strip of constant length.
import { ZONE } from '../../carslot.js';
import { TAU, analyticSurface, clamp, columns, emitSurface, lerp, linspace, pchipPts, vNorm, vScale, vSub } from './cad.js';
import { PKG } from './package.js';

const RUBBER_HEEL = -1.472, RUBBER_TIP = -.866;

// ---- The sweep ----------------------------------------------------------------------------------------------------------
// The wiper turns on a spindle in the cowl. A point of it has a distance r from the spindle and a height q along the spindle;
// the studio photographs locate the spindle and the parked tip.
const PIVOT = [0, .647, -1.607];             // in the mesh frame [w, h, s]
const SIN = .38, COS = Math.sqrt(1 - SIN * SIN);   // of the spindle's lean towards the front
const REACH = 32 * Math.PI / 180;            // from the middle, where it parks, to either stop
const ANGLES = 33, SECTIONS = 29;            // the table has a row for every section of the blade at every angle
const START = -1.474, STEP = (RUBBER_TIP - START) / (SECTIONS - 1);
const HEEL_AT = (RUBBER_HEEL - START) / STEP, PIN = Math.round((-1.15 - START) / STEP);   // sections at the rubber's heel and under the joint
const JOINT_HEIGHT = .022;                   // of the joint between arm and blade over the glass, along its normal

const toSpindle = (s, h) => [COS * s + SIN * h, COS * h - SIN * s];

// How a section at (r, q) meets the glass with the wiper turned by the angle whose sine and cosine are given: the gap to the glass, and
// the pitch and roll that bring its upright on to the normal of the glass, thickness and width unchanged.
function meetGlass(screen, r, q, { sin, cos }) {
  const s = PIVOT[2] + COS * r * cos - SIN * q, h = PIVOT[1] + SIN * r * cos + COS * q;
  const { h: glass, n: [ns, nw, nh] } = screen(s, r * sin);
  const ahead = SIN * nh + COS * ns, up = COS * nh - SIN * ns;
  const across = nw * cos - ahead * sin, along = nw * sin + ahead * cos;
  return { gap: glass - h, pitch: Math.atan2(SIN * up - COS * along, COS * up + SIN * along), roll: Math.asin(clamp(across, -1, 1)) };
}

// The joint of arm and blade stands over section PIN and rolls with it. Finds the section's place for which the arm keeps its length,
// with the small shift to the side that the roll causes.
function placeJoint(screen, [r, q], armLength, angle) {
  let aside, back, up;
  for (let k = 0; k < 14; k++) {
    const { gap, pitch, roll } = meetGlass(screen, r, q, angle), tilt = Math.asin(SIN) - pitch, height = JOINT_HEIGHT * Math.cos(roll);
    q += .8 * gap;
    aside = JOINT_HEIGHT * Math.sin(roll);
    back = height * Math.sin(tilt);
    up = height * Math.cos(tilt);
    r = Math.sqrt(armLength ** 2 - aside ** 2 - (q + up) ** 2) - back;
  }
  return { section: [r, q], joint: { r: r + back, q: q + up, aside } };
}

// Traces the blade both ways from the joint. Every section reaches the glass and keeps its distance from the one before.
function traceBlade(screen, rest, atJoint, angle) {
  const path = [];
  path[PIN] = atJoint;
  for (const way of [-1, 1]) for (let j = PIN + way; j >= 0 && j < SECTIONS; j += way) {
    const [r0, q0] = rest[j - way], [before, beforeQ] = path[j - way], squared = (rest[j][0] - r0) ** 2 + (rest[j][1] - q0) ** 2;
    let r, q = rest[j][1];
    for (let k = 0; k < 10; k++) {
      r = before + way * Math.sqrt(Math.max(0, squared - (q - beforeQ) ** 2));
      q += .8 * meetGlass(screen, r, q, angle).gap;
    }
    path[j] = [r, q];
  }
  return path;
}

// The table of the sweep from the parked middle to one stop. `screen(s, w)` gives the glass: its height h and normal n.
function makeWiper(screen) {
  // Height and pitch of every section as the mesh has it, and its place about the spindle.
  const sections = Array.from({ length: SECTIONS }, (_, j) => {
    const { h, n } = screen(START + STEP * j, 0);
    return [h, Math.atan2(-n[0], n[2])];
  });
  const rest = sections.map(([h], j) => toSpindle(START + STEP * j - PIVOT[2], h - PIVOT[1]));
  const tilt = Math.asin(SIN) - sections[PIN][1];
  const pin = [rest[PIN][0] + Math.sin(tilt) * JOINT_HEIGHT, rest[PIN][1] + Math.cos(tilt) * JOINT_HEIGHT];

  // Of every section the shift along the car and upwards, the pitch and the roll; of the arm its rise and its turn beside the blade.
  const table = [], arms = [], yaw = [], reach = [];
  for (let i = 0; i < ANGLES; i++) {
    const turned = REACH * i / (ANGLES - 1), angle = { sin: Math.sin(turned), cos: Math.cos(turned) };
    const { section, joint } = placeJoint(screen, rest[PIN], Math.hypot(...pin), angle), path = traceBlade(screen, rest, section, angle);
    arms.push(i ? Math.atan2(pin[1], pin[0]) - Math.atan2(joint.q, Math.hypot(joint.r, joint.aside)) : 0);
    yaw.push(i ? Math.atan2(joint.aside, joint.r) : 0);
    reach.push([path[0][0] + HEEL_AT * (path[1][0] - path[0][0]), path.at(-1)[0]]);
    path.forEach(([r, q], j) => {
      const dr = r - rest[j][0], dq = q - rest[j][1], { pitch, roll } = meetGlass(screen, r, q, angle);
      table.push([COS * dr - SIN * dq, SIN * dr + COS * dq, pitch - sections[j][1], roll].map(x => i ? +x.toFixed(7) : 0));
    });
  }
  const [height, pitch] = sections[PIN];
  return {
    pivot: PIVOT, axis: [0, COS, -SIN], max: REACH, start: START, step: STEP, count: SECTIONS, cols: ANGLES,
    joint: [0, height + JOINT_HEIGHT * Math.cos(pitch), START + STEP * PIN - JOINT_HEIGHT * Math.sin(pitch)],
    sections, table, arms, yaw, reach, arm: PKG.PART.WIPER_ARM, blade: PKG.PART.WIPER_BLADE,
  };
}

// ---- The parts as they lie parked -----------------------------------------------------------------------------------------
// Seen from the side the arm and the blade are deep, thin fairings: share along the arm, upper edge and lower edge [s, h].
const ARM = [
  [-.06, -1.6270, .6400, -1.5900, .6400], [0, -1.6307, .6571, -1.5844, .6612], [.06, -1.6353, .6736, -1.5768, .6715], [.11, -1.6330, .6866, -1.5652, .6833],
  [.16, -1.6280, .6945, -1.5520, .6930], [.21, -1.6198, .7007, -1.5400, .7003], [.30, -1.5685, .7233, -1.5150, .7145], [.40, -1.5086, .7490, -1.4790, .7320],
  [.52, -1.4248, .7845, -1.4130, .7590], [.64, -1.3404, .8172, -1.3340, .7925], [.76, -1.2554, .8510, -1.2483, .8278], [.86, -1.2040, .8712, -1.1937, .8506],
  [.90, -1.1834, .8793, -1.1851, .8529], [.93, -1.1730, .8827, -1.1765, .8505], [.96, -1.1627, .8818, -1.1690, .8465], [.98, -1.1524, .8760, -1.1625, .8432],
  [1, -1.1386, .8686, -1.1555, .8413], [1.03, -1.1172, .8590, -1.1427, .8440],
];
const ARM_STATIONS = [...linspace(-.06, .21, 9), .25, .29, .31, .335, ...linspace(.40, .84, 7), ...linspace(.87, 1.03, 13)];
// Half its breadth: a flared root, the stem, a step down to the thin arm and the knuckle over the blade.
const armBreadth = pchipPts([
  [-.06, .0095], [.02, .0085], [.10, .0062], [.17, .0052], [.29, .0049], [.335, .0032], [.70, .0031], [.88, .0034], [.95, .0043], [1, .0038], [1.03, .0029],
]);
const HEEL = -1.4735, TIP = -.8680, BLADE_BREADTH = .0027, RUBBER_BREADTH = .0017;
const bladeFoot = pchipPts([
  [HEEL, .7094], [-1.3828, .7478], [-1.3107, .7792], [-1.2471, .8062], [-1.1645, .8390], [-1.1070, .8629], [-1.0128, .8970], [-.9422, .9212], [TIP, .9425],
]);
const bladeCrown = pchipPts([
  [HEEL, .7110], [-1.4651, .7227], [-1.4551, .7325], [-1.4467, .7380], [-1.4181, .7550], [-1.3777, .7728], [-1.3065, .8022], [-1.2383, .8302], [-1.1937, .8488],
  [-1.1382, .8691], [-1.0943, .8855], [-1.0408, .9050], [-.9871, .9229], [-.9331, .9399], [-.9114, .9453], [-.8978, .9466], [-.8843, .9464], [-.8740, .9452], [TIP, .9432],
]);
// Both ends of the blade are round.
const END = [0, .003, .007, .012, .020];
const BLADE_STATIONS = [...END.map(d => HEEL + d), ...linspace(HEEL + .045, TIP - .045, 20), ...END.toReversed().map(d => TIP - d)];

// A closed body between two edges in the plane of the centre line: rows of the station and the edges' points [s, h], half its breadth,
// the stations of its sections and the number of points round each.
function addFairing(mesh, rows, breadth, stations, sides, zone, ao) {
  const edges = columns(rows, pchipPts), [first, last] = [rows[0][0], rows.at(-1)[0]], angles = linspace(0, TAU, sides + 1);
  const power = (x, k) => Math.sign(x) * Math.abs(x) ** k;
  const surface = analyticSurface((u, a) => {
    const x = clamp(u, first, last), [s1, h1, s0, h0] = edges.map(edge => edge.eval(x)), up = .5 + .5 * power(Math.sin(a), .8);
    return [lerp(s0, s1, up), breadth(x) * power(Math.cos(a), .55), lerp(h0, h1, up)];
  }, 1e-3, 1e-3);
  emitSurface(mesh, surface, stations, angles, { zone, ao, flip: surface.frame(lerp(first, last, .6), .01).n[1] < 0, mirror: false });
  for (const [u, inwards] of [[first, 1], [last, -1]]) {
    const [s1, h1, s0, h0] = edges.map(edge => edge.eval(u)), n = vNorm([h1 - h0, 0, s0 - s1]), middle = [(s0 + s1) / 2, 0, (h0 + h1) / 2];
    const out = vSub(middle, surface.frame(u + .02 * inwards * (last - first), 0).p), facing = n[0] * out[0] + n[2] * out[2] < 0 ? vScale(n, -1) : n;
    mesh.fan(middle, angles.slice(0, -1).map(a => surface.frame(u, a).p), facing, zone, ao, { closed: true });
  }
}

// The rubber reaches along the normal of the glass up into the blade, so that both ends of a rib move with one section.
function rubberRib(s, { h, n }, sink) {
  const lip = h - sink + .00016;
  let top, at = s;
  for (let i = 0; i < 5; i++) {
    top = bladeFoot.eval(clamp(at, HEEL, TIP)) + .002;
    at = s + (top - lip) * n[0] / n[2];
  }
  return [s, at, top, s, lip];
}

// `sink` is how far the glass lies under the skin that `screen` describes.
function addWiper(mesh, screen, sink) {
  const body = mesh.curPart;
  mesh.curPart = PKG.PART.WIPER_ARM;
  addFairing(mesh, ARM, u => armBreadth.eval(u), ARM_STATIONS, 14, ZONE.CARBON, .85);
  mesh.curPart = PKG.PART.WIPER_BLADE;
  const blade = BLADE_STATIONS.map(s => [s, s, bladeCrown.eval(s), s, Math.min(bladeFoot.eval(s), bladeCrown.eval(s) - .0006)]);
  addFairing(mesh, blade, () => BLADE_BREADTH, BLADE_STATIONS, 10, ZONE.CARBON, .85);
  const ribs = linspace(RUBBER_HEEL, RUBBER_TIP, 38);
  addFairing(mesh, ribs.map(s => rubberRib(s, screen(s, 0), sink)), () => RUBBER_BREADTH, ribs, 8, ZONE.TRIM, .5);
  mesh.curPart = body;
}

export { addWiper, makeWiper };
