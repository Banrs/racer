// The back of the Arête: engine cover between the buttresses, the cut-off tail with its line of light, exhausts, rain light and tow loop.
import { ZONE } from '../../carslot.js';
import { clamp, lerp, linspace, pchipPts, sstep, vAdd, vCross, vNorm, vScale, vSub } from '../rb17/cad.js';
import { circle, loft, plate, rounded as box, turned } from '../rb17/cabinForms.js';
import { TAIL } from './form.js';
import { CORNER, COVER_LINE, DECK_END, ROOF_END, ROOF_REAR, UNDER, bodyHeight, underFoot, undercut } from './body.js';
import { along, curve, drawPanels, panel, place, straight } from './cuts.js';
import { field, lines, lipEnd, mouth, onMouth, onPlan, roundCorners } from './aero.js';
import { honeycomb, insideOf, skinOver } from './shell.js';

const { CARBON, PAINT, TRIM, METAL, TAILLIGHT, RAINLIGHT, TOWSTRAP, ALLOY } = ZONE, mm = p => vScale(p, 1000);
const EDGE = {
  shut: { seam: true, r: .0013, turn: 1.28, depth: .010, inner: TRIM }, seat: { r: .0012, depth: .008, inner: TRIM }, louvre: { r: .0020, depth: .012, inner: CARBON, ao: .4 },
  panel: { r: .0020, depth: .006, inner: TRIM }, grille: { r: .0040, depth: .030, inner: TRIM, ao: .5 }, shelf: { rim: true, r: .011, turn: Math.PI / 2, depth: .044, inner: PAINT, ao: .6 }, window: { r: .0045, depth: .028, inner: TRIM, ao: .5 }, hem: { rim: true, r: .014, turn: 1.32, depth: .024, inner: PAINT, ao: .7 },
};

// ---- Engine cover ---------------------------------------------------------------------------------------------------------------------

const spine = pchipPts([[.55, 1.128], [.64, 1.1195], [.75, 1.100], [.90, 1.058], [1.05, 1.008], [1.20, .963], [1.35, .928], [1.50, .904], [1.62, .893], [1.80, .892]]);
const coverHeight = (s, w) => lerp(spine.eval(s) - .10 * w * w + .012 * sstep(.13, .10, Math.abs(w)) * sstep(.72, .95, s) * sstep(1.62, 1.45, s), bodyHeight(Math.min(s, 1.76), clamp(Math.abs(w), .002, .60)) - .0005, sstep(1.52, 1.70, s));
// Its edge follows the roof's, 3.5 mm inside.
const COVER_SIDE = (line => line.map(([s, w], i) => { const [a, b] = [line[Math.max(0, i - 1)], line[Math.min(line.length - 1, i + 1)]], l = Math.hypot(b[0] - a[0], b[1] - a[1]); return i ? [s + (b[1] - a[1]) / l * .0035, w - (b[0] - a[0]) / l * .0035] : [s + .0035, 0]; }))(curve(ROOF_REAR, .02)).filter(([s]) => s < 1.63);
// Slots swept back as the scales on the fender are, in two rows beside the spine.
const SLOTS = linspace(.98, 1.44, 6), SWEEP = .22, outer = s => COVER_SIDE.reduce((w, q) => (q[0] < s + .05 ? q[1] : w), .3) - .062, slotAt = (s, w) => s + SWEEP * (w - .150);
function addEngineCover(mesh, bare) {
  const surface = field(coverHeight, [ROOF_END, 1.78, 0, .62]), last = COVER_LINE.filter(([s, w]) => w < .37), join = [1.688, .3735];
  const outline = [[straight('', [DECK_END, 0], COVER_SIDE[0], 36), onPlan('seat', [...COVER_SIDE, join], 1, .015), onPlan('shut', [join, ...last], 1, .012)]];
  const slots = SLOTS.map(s => { const w = outer(s); return ring('louvre', [[s, .150, .010], [slotAt(s, w), w, .010], [slotAt(s, w) + .034, w, .010], [s + .034, .150, .010]]); });
  drawPanels(mesh, { cover: Object.assign(panel(surface, [[...outline, ...slots]]), { zone: CARBON }) }, EDGE);
  for (const s0 of SLOTS) { const w = outer(s0); mesh.mirrored(() => loft(mesh, linspace(.142, w + .008, 15).map(x => { const s = slotAt(s0, x), along = (x - .142) / (w - .134), k = sstep(0, .22, along) * sstep(1, .78, along), h = q => coverHeight(q, x); return [[-.016, -.0022], [.002, .0055 * k - .001], [.022, .0140 * k - .001], [.044, .0185 * k - .001], [.0455, .0170 * k - .002], [.043, .0155 * k - .003], [.022, .0110 * k - .004], [.002, .0025 * k - .004], [-.016, -.005]].map(([d, y]) => mm([s + d, x, h(s + d) + y])); }), CARBON, .95)); }
  if (bare) return;
  // Below it all is dark.
  mesh.mirrored(() => { const rows = linspace(.80, 1.66, 8).map(s => linspace(0, .36, 5).map(w => mesh.v([s, w, coverHeight(s, w) - .07], [0, 0, 1], TRIM, .08))); for (let i = 1; i < rows.length; i++) for (let j = 1; j < 5; j++) mesh.quad(rows[i - 1][j - 1], rows[i - 1][j], rows[i][j], rows[i][j - 1]); });
}
// A closed outline of [a, b, radius] on a field, as four edges.
function ring(name, corners, way = 1) {
  const points = roundCorners(corners.map(c => [c[0], c[1]]), corners.map(c => c[2])).map(([a, b]) => [a, way * b]), all = [...points, points[0]], cut = [0, 1, 2, 3, 4].map(k => Math.round(points.length * k / 4));
  return [0, 1, 2, 3].map(k => along(name, dense(all.slice(cut[k], cut[k + 1] + 1))));
}
const dense = (points, step = .02) => points.slice(1).flatMap((q, i) => { const p = points[i], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / step)); return linspace(0, 1, n + 1).slice(i ? 1 : 0).map(t => [lerp(p[0], q[0], t), lerp(p[1], q[1], t)]); });

// ---- The tail --------------------------------------------------------------------------------------------------------------------------
// Two faces, both bowed as the edge of the skin is. Below the low crease the quarters' paint runs on across the car as the bumper: its upper
// edge is a shelf, it leans in towards the foot, and its corners are cut back so that the tyres stand free. Above it, set back under the edge
// of the deck, the dark panel with the light and the exhausts. Every opening ends in a blunt point, as the one at the front does.

const SHELF = w => .612 - .007 * (1 - (w / .94) ** 2);
// A sheet over (w, h) that looks aft: it ends inside the skin at the station t, and on the centre line it stands at `middle`.
function facing(t, inset, middle, out = 0) {
  const edge = linspace(.44, 1, 90).map(v => { const { p, n } = TAIL.frame(t, v); return vSub(p, vScale(n, inset)); });
  const side = edge.filter((p, i) => i && p[2] < .86).toReversed().filter((p, i, all) => !i || p[2] > all[i - 1][2] + 1e-5), at = [0, 1].map(k => pchipPts([...side.map(p => [p[2], p[k]]), [.95, side.at(-1)[k] + (k ? -.02 : .004)]]));
  const place = (w, h) => { const c = middle.eval(h), [s, W] = at.map(f => f.eval(clamp(h, .29, .95))); return c - (c - s) * Math.abs(w / W) ** 2.4 + out; };
  return { place, side: at[1], domain: [0, 1.05, .30, .97], frame(w, h) { const e = 2e-4, sw = (place(w + e, h) - place(w - e, h)) / (2 * e), sh = (place(w, h + e) - place(w, h - e)) / (2 * e), su = [sw, 1, 0], sv = [sh, 0, 1]; return { p: [place(w, h), w, h], n: vNorm(vCross(su, sv)), su, sv }; } };
}
const LOWER = pchipPts([[.30, 1.985], [.345, 2.001], [.45, 2.050], [.56, 2.087], [.62, 2.096], [.97, 2.094]]), UPPER = pchipPts([[.30, 2.036], [.62, 2.036], [.80, 2.040], [.97, 2.052]]);
const FACE = facing(2.092, .005, LOWER), PANEL = facing(2.052, .006, UPPER), tailFace = FACE.place, lampFace = PANEL.place;
// Openings on the centre line, from its top to its bottom.
const opening = (top, corners, bottom) => [[0, top], ...roundCorners([...corners.map(c => c.slice(0, 2)), [0, bottom], [0, top]], [...corners.map(c => c[2]), 1e-4, 1e-4]).filter(([w]) => w > .002), [0, bottom]];
const GRILLE = opening(.838, [[.640, .834, .020], [.712, .786, .020], [.606, .655, .030]], .649), SLOT = opening(.486, [[.590, .486, .016], [.636, .456, .014], [.566, .389, .022]], .387);
const EXHAUST = { w: .125, h: .742, r: .047 }, EXHAUST_TIP = [lampFace(.125, .742) + .030, .125, .742];
const apart = points => points.filter((p, i, all) => !i || Math.hypot(p[0] - all[i - 1][0], p[1] - all[i - 1][1]) > 1e-6);
const meshed = polygon => insideOf([[-.01, polygon[0][1]], ...polygon, [-.01, polygon.at(-1)[1]]]);
function addTailPanel(mesh, bare) {
  // The bumper: along the shelf to the quarter, down inside its edge, then in along the cut corner and across at the foot.
  const wide = h => FACE.side.eval(h), shelf = linspace(0, wide(.612), 40).map(w => [w, SHELF(w)]), flank = linspace(.612, .512, 10).map(h => [wide(h), h]);
  const hem = apart(roundCorners([flank.at(-1), [wide(.500), .500], [underFoot(1.97), .3475], [0, .3455]], [0, .010, .045, 0])), axis = (a, b) => along('', dense([[0, a], [0, b]]));
  drawPanels(mesh, { tail: Object.assign(panel(FACE, [[[
    along('shelf', dense(shelf)), along('panel', dense(flank)), along('hem', dense(hem)), axis(.3455, .387), along('window', dense(SLOT.toReversed())), axis(.486, SHELF(0)),
  ]]]), { zone: PAINT }) }, EDGE);
  // The dark panel above it, just inside the skin.
  const rim = linspace(.002, .985, 140).map(v => { const { p, n } = TAIL.frame(2.052, v); return [Math.max(0, p[1] - .006 * n[1]), p[2] - .006 * n[2]]; }).filter(([, h]) => h > .590), low = rim.at(-1)[1];
  drawPanels(mesh, { lamp: Object.assign(panel(PANEL, [[[
    along('panel', dense(rim)), along('', dense([rim.at(-1), [0, low]])), axis(low, .649), along('grille', dense(GRILLE.toReversed())), axis(.838, rim[0][1]),
  ]]]), { zone: CARBON }) }, EDGE);
  // From the foot of the bumper to the lip of the diffuser.
  mesh.mirrored(() => { const rows = linspace(0, 1, 20).map(x => { const w = onMouth(1.98, x)[1], top = [lipEnd(w) - .115, w, onMouth(lipEnd(w) - .115, x)[2] + .020]; return [top, [tailFace(w, .347) - .001, w, .3475]].map(p => mesh.v(p, [-.6, 0, .8], CARBON, .3)); }); for (let i = 1; i < rows.length; i++) mesh.quad(rows[i - 1][0], rows[i - 1][1], rows[i][1], rows[i][0]); });
  if (bare) return;
  // The mesh in both openings, and the dark behind it all.
  const upper = meshed(GRILLE), lower = meshed(SLOT), clear = (w, h) => upper(w, h) && Math.hypot(w - EXHAUST.w, h - EXHAUST.h) > EXHAUST.r + .004, beside = (w, h) => lower(w, h) && w > RAIN.half;
  mesh.mirrored(() => {
    honeycomb(mesh, [0, .72, .64, .85], clear, (w, h) => [lampFace(w, h) - .022, w, h], [1, 0, 0], { pitch: .022, bar: .0024 });
    honeycomb(mesh, [0, .65, .38, .50], beside, (w, h) => [tailFace(w, h) - .026, w, h], [1, 0, 0], { pitch: .022, bar: .0024 });
    const back = linspace(0, 1, 9).map(x => [.352, .47, .55, .86].map(h => { const w = x * (h < .5 ? undercut(1.88, h) - .006 : .90); return mesh.v([1.885 - .07 * (w / .95) ** 2, w, h], [1, 0, 0], TRIM, .05); })); for (let i = 1; i < back.length; i++) for (const k of [1, 2, 3]) mesh.quad(back[i - 1][k - 1], back[i - 1][k], back[i][k], back[i][k - 1]);
    exhaust(mesh);
  });
}
function exhaust(mesh) {
  const [s, w, h] = EXHAUST_TIP, { r } = EXHAUST, at = (s, q) => circle(w, h, q * 1000, 36).map(([a, b]) => [s * 1000, (a - w) + w * 1000, (b - h) + h * 1000]);
  loft(mesh, [[s - .15, r], [s - .005, r], [s - .0005, r - .0012], [s + .001, r - .0035], [s - .0005, r - .0055], [s - .005, r - .0065]].map(q => at(...q)), ALLOY, .85, false);
  loft(mesh, [[s - .005, r - .0065], [s - .05, r - .007], [s - .15, r - .008]].map(q => at(...q)), METAL, .25, 'end', { hollow: true });
}
// One line of light: under the edge of the deck, round the corner and down to the shelf.
const TAIL_LINE = [[0, .880], [.25, .879], [.48, .874], [.64, .867], [.745, .857], [.812, .832], [.842, .785], [.866, .715], [.884, .640]];
function addTailLight(mesh) {
  const path = curve(TAIL_LINE, .018), at = (i, out, side) => { const [w, h] = path[i], a = path[Math.max(0, i - 1)], b = path[Math.min(path.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l], q = [Math.max(0, w + n[0] * side), h + n[1] * side]; return mm([lampFace(...q) + out, ...q]); };
  mesh.mirrored(() => {
    loft(mesh, path.map((_, i) => [[-.004, .0075], [.0110, .0062], [.0140, .0036], [.0140, -.0036], [.0110, -.0062], [-.004, -.0075]].map(q => at(i, ...q))), TAILLIGHT, 1, 'end');
    for (const s of [1, -1]) loft(mesh, path.map((_, i) => [[-.004, .0084], [.0100, .0084], [.0112, .0098], [.0085, .0150], [-.004, .0190]].map(([o, d]) => at(i, o, s * d))), TRIM, .8, 'end');
  });
}
const RAIN = { half: .059, tall: .038 }, RAIN_LAMP = [tailFace(0, .4365) + .006, 0, .4365];
function addFittings(mesh) {
  // The rain light in the middle of the lower opening: fifteen lamps in a case.
  const [s, , h] = RAIN_LAMP, frame = (x, y, z) => [s * 1000 + z, x, h * 1000 + y];
  plate(mesh, frame, TRIM, box(0, 0, 2000 * RAIN.half, 2000 * RAIN.tall, 9), -40, 2, 2, .8); plate(mesh, frame, METAL, box(0, 0, 106, 64, 6), 1, 2.6, .5, .5);
  for (let i = 0; i < 5; i++) for (let j = 0; j < 3; j++) turned(mesh, frame, RAINLIGHT, 20 * (i - 2), 20 * (j - 1), [[2, 8.4], [3.6, 8], [5, 5.4]], 14);
  // The tow loop hangs in the same opening.
  const from = tailFace(.5, .44), loop = [[-.12, .466], [-.050, .470], [-.008, .456], [.002, .432], [-.010, .410], [-.12, .404]].map(([s, h]) => mm([from + s, .500, h]));
  const fine = loop.slice(1).flatMap((q, i) => linspace(0, 1, 5).slice(i ? 1 : 0).map(t => vAdd(loop[i], vScale(vSub(q, loop[i]), t))));
  loft(mesh, fine.map((p, i) => { const a = fine[Math.max(0, i - 1)], b = fine[Math.min(fine.length - 1, i + 1)], t = vNorm(vSub(b, a)), n = vNorm(vCross(t, [0, 1, 0])); return [[-15, -1.4], [15, -1.4], [15, 1.4], [-15, 1.4]].map(([x, y]) => vAdd(vAdd(p, [0, x, 0]), vScale(n, y))); }), TOWSTRAP, .95);
}

// What closes the tail behind the wheel: from the edge of the quarter the body is drawn in to a foot, from there a floor runs to the wall of
// the diffuser, and that wall goes up to the diffuser's roof.
function addTailFloor(mesh) {
  const edge = curve(CORNER, .02).filter(([s]) => s > 1.735), inner = s => mouth(s).wide - .020, down = [0, 0, -1];
  mesh.mirrored(() => {
    const flank = edge.map(([s, h], i) => linspace(0, 1, 9).map(x => { const z = lerp(h + .003, UNDER, x), w = undercut(s, z) - .003 * (1 - x); return [i === edge.length - 1 ? tailFace(w, z) - .004 : Math.min(s, tailFace(w, z) - .004), w, z]; }));
    skinOver(mesh, flank, [0, 1, -.5], () => [CARBON, .7]);
    const foot = [[1.690, underFoot(1.690)], [1.715, underFoot(1.715)], ...flank.map(row => row.at(-1))].map(([s, w]) => [w, inner(s)].map((W, k) => mesh.v([s, W, UNDER], down, CARBON, .4 - .2 * k)));
    for (let i = 1; i < foot.length; i++) mesh.quad(foot[i - 1][0], foot[i - 1][1], foot[i][1], foot[i][0]);
    const wall = linspace(1.690, 1.990, 20).map(s => [onMouth(s, 1.6)[2] - .002, UNDER + .003].map(h => mesh.v([s, inner(s), h], [0, 1, 0], CARBON, .3)));
    for (let i = 1; i < wall.length; i++) mesh.quad(wall[i - 1][0], wall[i - 1][1], wall[i][1], wall[i][0]);
    const cap = [.590, inner(1.690) + .001].map(w => [onMouth(1.690, .9)[2] - .002, UNDER + .003].map(h => mesh.v([1.690, w, h], [-1, 0, 0], CARBON, .2))); mesh.quad(cap[0][0], cap[0][1], cap[1][1], cap[1][0]);
  });
}

// `bare` leaves out what is finer than the wind tunnel's cells, and what closes the openings to the eye but not to the air.
const addRear = (mesh, { bare = false } = {}) => { addEngineCover(mesh, bare); addTailPanel(mesh, bare); addTailFloor(mesh); if (!bare) { addTailLight(mesh); addFittings(mesh); } };

export { EXHAUST_TIP, RAIN_LAMP, TAIL_LINE, addRear, lampFace, tailFace };
