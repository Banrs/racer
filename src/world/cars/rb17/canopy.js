// The canopy: windscreen and side windows, the woven roof, and the doors' skins with the hinge covers and the handles.
import { ZONE } from '../../carslot.js';
import { TAU, emitTrimFlange, linspace, vCross, vNorm } from './cad.js';
import { DOOR, GROOVE, HINGE, PADDLE, ROOF, SCREEN, SCREEN_BORDER, SEAM, SEAT, SHUT, WINDOW, WINDOW_CLEAR } from './canopyLines.js';
import { skin, under } from './canopySkin.js';
import { doorPair } from './doors.js';
import { FOOT } from './intake.js';
import { inset, intersect, panel, runs, subtract } from './outline.js';

// ---- How a panel is cut ----
// Edges of the carbon: radius, depth of the return.
const edge = (rollR, depth, rollSegs = 2) => (
  { rollR, depth, rollSegs, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .92, aoEnd: .25 });
const EDGES = { shut: edge(.0014, .0070, 3), seat: edge(.0007, .0050), groove: edge(.0006, .0034), seam: edge(.0004, .0022), sill: edge(.0005, .0038) };
// How far a panel stays off each kind of line, up to where its edge begins to turn down.
const CLEARANCE = {
  middle: 0, foot: 0, sill: EDGES.sill.rollR, seat: EDGES.seat.rollR, shut: SHUT / 2 + EDGES.shut.rollR,
  groove: GROOVE / 2 + EDGES.groove.rollR, seam: SEAM / 2 + EDGES.seam.rollR,
};
// The outline of the panel inside its lines, and that of the opening round a part let into it.
const cut = (outline, surface = skin, more = {}) => inset(surface, outline, tag => more[tag] ?? CLEARANCE[tag]);
const around = outline => inset(skin, outline, tag => -CLEARANCE[tag]);
const weave = { zone: ZONE.CARBON, ao: .96 };

// Draws one side of the car and its mirror image; `moving` parts belong to the doors.
function mirrored(mesh, draw, moving = false) {
  const start = mesh.vertexCount;
  mesh.mirrored(draw);
  if (moving) doorPair(mesh, start);
}

// ---- Glass ----
const GLASS_SINK = .0003, GLASS = .0042;     // the glass lies this far under the carbon; its thickness
const LINING = .020;                         // depth of the inner mouldings
const glassFace = under(skin, GLASS_SINK), inside = under(skin, GLASS_SINK + GLASS), printed = under(skin, GLASS_SINK + GLASS + .0004);

// Both faces of a pane. Its polished edge is opaque: it must not shine through the next pane.
const ARRIS = .0007, paneEdge = { ...edge(ARRIS, GLASS - ARRIS), aoEnd: .4 };
const PANE_CLEARANCE = { middle: 0, seat: SEAT + ARRIS, shut: SHUT / 2 + ARRIS };
// The windscreen is drilled for the studs that hold it, [s, w] in mm (001, 002, 003, 005, 012).
const STUDS = [[-1521, 95], [-1310, 272], [-1057, 385], [-789, 465.5], [-703, 418], [-636, 302.6], [-786, 110]], STUD_HOLE = .0059;
const studHoles = STUDS.map(([s, w]) => {
  const { p, n, su } = skin.frame(s / 1000, w / 1000), e = vNorm(su), g = vCross(n, e);
  return linspace(0, TAU, 13).slice(1).map(a => [0, 1].map(k => p[k] + STUD_HOLE * (Math.cos(a) * e[k] + Math.sin(a) * g[k]))).map(q => [...q, 'stud']);
});
function addPane(mesh, glazing, outline, moving, holes = []) {
  const outer = inset(skin, outline, tag => PANE_CLEARANCE[tag]);
  mirrored(glazing, () => {
    panel(glazing, glassFace, { outer, holes }, { zone: ZONE.GLASS, pitch: .016 });
    panel(glazing, inside, { outer, holes }, { zone: ZONE.GLASS, flip: true });
  }, moving);
  mirrored(mesh, () => {
    const points = outer.map(([u, v, tag]) => ({ u, v, tag }));
    for (const { style, ...run } of runs(points, { seat: paneEdge, shut: paneEdge })) emitTrimFlange(mesh, glassFace, run, { ...style, mirror: false });
  }, moving);
}

// The black border printed on the inside of a pane. It turns in at the clear glass, down to the inner moulding.
const BORDER_CLEARANCE = { middle: 0, clear: 0, seat: .004, shut: .004 };
const reveal = { ...edge(.0004, LINING - GLASS - .0009, 1), zone: ZONE.TRIM, aoStart: .6, aoEnd: .3 };
function addBorder(mesh, outline, holes, moving) {
  const outer = inset(skin, outline, tag => BORDER_CLEARANCE[tag]);
  mirrored(mesh, () => panel(mesh, printed, { outer, holes }, { zone: ZONE.TRIM, ao: .8, edges: { clear: reveal } }), moving);
}

// ---- Carbon ----
// The foot of the intake is part of the roof's skin, down to its last vertex.
function withFoot(outline) {
  const first = outline.findIndex(([, , tag]) => tag === 'foot'), rest = outline.filter(([, , tag]) => tag !== 'foot');
  const foot = FOOT.map((p, i) => [...p, i < FOOT.length - 1 ? 'foot' : 'seam']);
  return [...rest.slice(0, first), ...foot, ...rest.slice(first + 1)];
}
function addRoof(mesh) {
  const outer = withFoot(subtract(cut(ROOF), around(HINGE)));
  mirrored(mesh, () => panel(mesh, skin, { outer }, { ...weave, edges: EDGES }));
}

// Dark beds close the joints round the hinge cover and the paddle.
const BED = { zone: ZONE.TRIM, ao: .18 }, BED_MARGIN = .004;
function addDoors(mesh) {
  const door = cut(DOOR), hinge = cut(HINGE), paddle = cut(intersect(PADDLE, DOOR)), covers = [HINGE, PADDLE];
  const outer = covers.reduce((rest, cover) => subtract(rest, around(cover)), door);
  const paddleEdge = edge(EDGES.shut.rollR, .020, 3);
  mirrored(mesh, () => {
    panel(mesh, skin, { outer }, { ...weave, edges: EDGES });
    // The hinge cover is a thin plate that rises with the door. The paddle turns down into the jamb.
    panel(mesh, skin, { outer: hinge }, { ...weave, ao: .92, edges: EDGES });
    panel(mesh, under(skin, .0040), { outer: hinge }, { zone: ZONE.CARBON, ao: .54, flip: true, pitch: .06 });
    panel(mesh, skin, { outer: paddle }, { ...weave, edges: { ...EDGES, shut: paddleEdge } });
    for (const cover of covers) panel(mesh, under(skin, .0042), { outer: intersect(inset(skin, cover, -BED_MARGIN), door) }, BED);
  }, true);
  const besideDoor = subtract(inset(skin, HINGE, -BED_MARGIN), around(DOOR));
  mirrored(mesh, () => panel(mesh, under(skin, .010), { outer: besideDoor }, BED));
}

function addCanopy(mesh, glazing) {
  addPane(mesh, glazing, SCREEN, false, studHoles);
  addPane(mesh, glazing, WINDOW, true);
  addBorder(mesh, SCREEN_BORDER, [], false);
  addBorder(mesh, WINDOW, [WINDOW_CLEAR], true);
  addRoof(mesh);
  addDoors(mesh);
}

export { EDGES, GLASS_SINK, LINING, STUDS, addCanopy, cut, edge, glassFace, mirrored, weave };
