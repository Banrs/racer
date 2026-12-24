// Small parts on the canopy: fasteners, the levers that release the doors and the painted link of the lower door hinge.
import { ZONE } from '../../carslot.js';
import { TAU, analyticSurface, emitRod, lerp, linspace, vAdd, vCross, vDot, vNorm, vScale, vSub } from './cad.js';
import { loft, rounded } from './cabinForms.js';
import { panelFrame, panelHeight } from './body.js';
import { STUDS, edge, glassFace, mirrored } from './canopy.js';
import { CORNER_PIECE } from './canopyLines.js';
import { skin } from './canopySkin.js';
import { addDoorJournals, heelEnd, hingeOutline } from './doors.js';
import { panel, thin } from './outline.js';
import { greenhouseEdge } from './package.js';

// A turned part on `surface` at [s, w] in mm: its rows are radius, height, and the zone and the shade of the face up to the next
// row, mm. Its flat face may have a dark recess, an outline [x, y] about its centre. A part that is not round has a `shape`, the arcs
// it is made of: at each angle the centre of the arc and how much larger its radius is. `turn` is in degrees from aft to outboard.
function addTurned(mesh, [s, w], { rows, recess, shape, turn = 0 }, count = 16, surface = skin) {
  const f = surface.frame(s / 1000, w / 1000), aft = vNorm(f.su), out = vCross(f.n, aft), t = turn * TAU / 360;
  const e = vAdd(vScale(aft, Math.cos(t)), vScale(out, Math.sin(t))), g = vCross(f.n, e), arcs = shape ?? linspace(0, TAU, count + 1).map(a => [a, 0, 0, 0]);
  const at = (x, y, h) => vAdd(f.p, vAdd(vAdd(vScale(e, x / 1000), vScale(g, y / 1000)), vScale(f.n, h / 1000)));
  const round = (r, h) => arcs.map(([a, x, y, more]) => at(x + (r + more) * Math.cos(a), y + (r + more) * Math.sin(a), h));
  for (let k = 0; k + 1 < rows.length; k++) {
    const [r0, h0, zone, ao = .85] = rows[k], [r1, h1] = rows[k + 1];
    if (r1 === 0) { mesh.fan(at(0, 0, h1), round(r0, h0).slice(1), f.n, zone, ao, { closed: true }); continue; }
    const slope = a => vAdd(vScale(f.n, r0 - r1), vAdd(vScale(e, Math.cos(a) * (h1 - h0)), vScale(g, Math.sin(a) * (h1 - h0))));
    const [a, b] = [round(r0, h0), round(r1, h1)].map(ring => ring.map((p, i) => mesh.v(p, slope(arcs[i][0]), zone, ao)));
    for (let i = 0; i + 1 < arcs.length; i++) mesh.quad(a[i], a[i + 1], b[i + 1], b[i]);
  }
  const h = rows.at(-1)[1] + ON_TOP;
  if (recess) mesh.fan(at(0, 0, h), recess.map(([x, y]) => at(x, y, h)), f.n, ZONE.TRIM, .12, { closed: true });
}
const ON_TOP = .1;      // a recess is drawn this far above the face, mm
// A cross and, on the studs, one narrow slot through a small hole.
const CROSS = [[1, 0], [0, 1], [-1, 0], [0, -1]].flatMap(([c, d]) => [[2.1, -.35], [2.1, .35], [.35, .35]].map(([x, y]) => [c * x - d * y, d * x + c * y]));
const SLOT = [1, -1].flatMap(way => [[3.5, -.28], [3.5, .28], ...linspace(.3, Math.PI - .3, 5).map(a => [.95 * Math.cos(a), .95 * Math.sin(a)])].map(([x, y]) => [way * x, way * y]));

// The windscreen is held by studs whose heads are level with the glass. Below the head is a waist and a second lobe as wide as the head
// (001, 002, 012), here in the room above the printed border. Heights from the face of the glass.
const GLASS_FASTENER = {
  rows: [[5.4, -4.9, ZONE.TRIM], [5.8, -3.6, ZONE.TRIM], [4.2, -2.6, ZONE.TRIM], [5.8, -1.6, ZONE.TRIM], [5.8, .1, ZONE.METAL], [5.6, .25, ZONE.METAL], [0, .25]], recess: SLOT,
};
// A screw flush with the carbon, and the larger one in the door: a head with a socket inside a collar (003, 004, 012).
const SCREW = { rows: [[4.1, .05, ZONE.TRIM], [3.8, .25, ZONE.TRIM], [0, .25]], recess: CROSS };
const DOOR_SCREW = {
  rows: [[6.3, .05, ZONE.METAL], [5.9, .4, ZONE.TRIM], [4.4, .4, ZONE.TRIM, .3], [4.2, .1, ZONE.TRIM, .2], [3.7, .1, ZONE.TRIM, .3], [3.5, .35, ZONE.TRIM], [1.5, .35, ZONE.TRIM, .2], [1.3, .1, ZONE.TRIM, .12], [0, .1]],
};
const ROOF_POINTS = [[-595.3, 286.6], [-566.7, 227.6], [-719.4, 176.8]], DOOR_POINT = [-18, 462];

// A release lever: a rod with a domed end that rises from a flat foot, a round boss with a short tab along the strip behind it.
// Lengths in mm; the rod's direction is [aft, outboard, up] in the frame of the car. Solved from its tip and its axis in 001 to 004,
// 006, 007, 011 and 012; the foot from 002, 011 and 012.
const ROD = 2.8, BOSS = 4.7, FOOT = [[BOSS, -.3], [BOSS, .9], [BOSS - 1.1, 2], [0, 2]];
const TAB = { x: 8.5, y: 1.6, corner: 2.5 - BOSS }, SIDE = 1.5;   // centres of the tab's two corners; its sides face this angle, radians
const FOOT_SHAPE = [
  ...linspace(0, SIDE, 4).map(a => [a, TAB.x, TAB.y, TAB.corner]), ...linspace(SIDE, TAU - SIDE, 10).map(a => [a, 0, 0, 0]),
  ...linspace(TAU - SIDE, TAU, 4).map(a => [a, TAB.x, -TAB.y, TAB.corner]), [TAU, TAB.x, TAB.y, TAB.corner],
];
const DOME = [0, .7, 1.2].map(a => [Math.sin(a), Math.cos(a)]);   // [height, radius] of its rings, on a ball of radius 1
const ROOF_LEVER = { at: [-492.6, 315.4], foot: [2.2, 1.5], turn: 20, way: [-.197, .671, .715], length: 24.4 };
const SILL_LEVER = { at: [-703.5, 528.4], foot: [1.7, 1.8], turn: 10, way: [-.08, .688, .721], length: 23 };
function addLever(mesh, surface, zone, { at, foot, turn, way, length }) {
  const { p } = surface.frame(at[0] / 1000, at[1] / 1000);
  emitRod(mesh, p, vAdd(p, vScale(vNorm(way), length / 1000)), [[0, ROD / 1000], ...DOME.map(([x, r]) => [1 - ROD * (1 - x) / length, r * ROD / 1000])],
    { nSect: 12, zone, ao: .9, tapered: true, mirror: false, capStart: false, refUp: [1, 0, 0] });
  addTurned(mesh, at.map((x, k) => x + foot[k]), { rows: FOOT.map(row => [...row, zone]), shape: FOOT_SHAPE, turn }, 0, surface);
}

// The lower hinge is a link with a painted face, tangent to the bonnet ahead of its joint with the clam and to the clam behind it.
const PAINT_JOINT = [-.781, -.761];
function linkHeight(s, w) {
  const [a, b] = PAINT_JOINT;
  if (s <= a) return panelHeight('bonnet', s, w);
  if (s >= b) return panelHeight('clam', s, w);
  const front = panelFrame('bonnet', a, w), rear = panelFrame('clam', b, w), t = (s - a) / (b - a), q = 1 - t;
  return lerp(front.p[2], rear.p[2], t * t * (3 - 2 * t)) + t * q * (b - a) * (t * rear.n[0] / rear.n[2] - q * front.n[0] / front.n[2]);
}
const link = analyticSurface((s, w) => [s, w, linkHeight(s, w)]);
const linkUnder = depth => ({ frame(s, w) { const f = link.frame(s, w); return { ...f, p: vSub(f.p, vScale(f.n, depth)) }; } });

// Below the face a web widens into a shoe inside the return of the window: s, then the edges of the section across the sill, mm.
const WEB = [[-829, 16, 20], [-826, 14, 21], [-814, 13, 21], [-764, 12, 21], [-760, 8, 21], [-757, -3, 21], [-754, -6, 21], [heelEnd * 1000 - 4, -6, 21], [heelEnd * 1000 - 2, -5, 20]];
const WEB_DEPTH = -8;   // of its middle below the sill, mm: out of sight in the gap round the painted face
const SOCKET = 3;   // the row where the web, turned metal so far, enters its carbon socket

function addHingeLink(mesh) {
  const outline = inset => ({ outer: hingeOutline(inset).map(p => [...p, 'edge']) });
  mirrored(mesh, () => panel(mesh, linkUnder(.0118), outline(-.0006), { zone: ZONE.TRIM, ao: .29, pitch: .02 }));
  mirrored(mesh, () => {
    const rim = { rollR: .0005, depth: .003, rollSegs: 2, depthSegs: 1, zone: ZONE.PAINT, innerZone: ZONE.MACHINED, aoEnd: .62 };
    panel(mesh, link, outline(.00345), { zone: ZONE.PAINT, ao: 1, edges: { edge: rim } });
    panel(mesh, linkUnder(.0035), outline(.00295), { zone: ZONE.MACHINED, ao: .73, flip: true, pitch: .02 });
    const web = WEB.map(([s, a, b]) => {
      const { w, h } = greenhouseEdge(s / 1000);
      return rounded((a + b) / 2, WEB_DEPTH, b - a, 5, 1.2, 2).map(([d, y]) => [s, 1000 * w + d, 1000 * h + y - .56 * Math.max(0, d)]);
    });
    loft(mesh, web.slice(0, SOCKET + 1), ZONE.MACHINED, .72, 'start');
    loft(mesh, web.slice(SOCKET), ZONE.CARBON, .54, 'end');
  }, true);
  mirrored(mesh, () => addLever(mesh, link, ZONE.MACHINED, SILL_LEVER), true);
  addDoorJournals(mesh, ZONE.TRIM);
}

// A flat dark ribbon along a line, `lift` above the skin or below it: a joint too fine to cut, or the bed under one that is cut.
// It starts square to the line, or along the direction `mitre` in plan.
function addRibbon(mesh, line, half, lift, { surface = skin, mitre } = {}) {
  const f = thin(surface, line, .0003, .08).map(([s, w]) => surface.frame(s, w));
  const rows = f.map(({ p, n, su, sv }, i) => {
    let side = vNorm(vCross(n, vSub(f[Math.min(i + 1, f.length - 1)].p, f[Math.max(i - 1, 0)].p)));
    if (mitre && i === 0) {
      const slant = vAdd(vScale(su, mitre[0]), vScale(sv, mitre[1]));
      side = vScale(slant, 1 / vDot(slant, side));
    }
    return [-1, 1].map(k => mesh.v(vAdd(p, vAdd(vScale(side, k * half), vScale(n, lift))), n, ZONE.TRIM, lift > 0 ? .3 : .12));
  });
  for (let i = 0; i + 1 < rows.length; i++) mesh.quad(rows[i][0], rows[i + 1][0], rows[i + 1][1], rows[i][1]);
}

function addFittings(mesh) {
  mirrored(mesh, () => {
    for (const at of STUDS) addTurned(mesh, at, GLASS_FASTENER, 20, glassFace);
    for (const at of ROOF_POINTS) addTurned(mesh, at, SCREW);
    addRibbon(mesh, CORNER_PIECE, .0006, .00015);
  });
  mirrored(mesh, () => {
    addTurned(mesh, DOOR_POINT, DOOR_SCREW, 20);
    addLever(mesh, skin, ZONE.TRIM, ROOF_LEVER);
  }, true);
  addHingeLink(mesh);
}

export { SCREW, addFittings, addRibbon, addTurned };
