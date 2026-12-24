// Wheels of the Arête (18 inch, one central nut, steel discs), and the calipers, uprights and wheel houses that stay with the car.
// Turned parts are in millimetres from the hub: r from the axle, a along it, outboard positive (rb17/wheelLathe.js).
import { ZONE } from '../../carslot.js';
import { CarMesh, clamp, lerp, linspace, sstep, vAdd, vCross, vNorm, vScale, vSub } from '../rb17/cad.js';
import { circle, loft, tube } from '../rb17/cabinForms.js';
import { MM, evenly, onBothSides, polar, section, turn, welder } from '../rb17/wheelLathe.js';
import { PKG } from './form.js';
import { PART } from './parts.js';

const { TYRE, METAL, DISC, MACHINED, TRIM, SWITCH_YELLOW, SWITCH_BLUE, CARBON, ALLOY } = ZONE, RAD = Math.PI / 180;
const FRONT = { tyre: PKG.tyreF, s: PKG.sFront, half: PKG.halfTrackF, disc: { r1: 195, r0: 128, thick: 36, a: 30 }, face: { hub: 58, rim: 126 }, caliper: [148, 212], reach: 60, right: PART.UPRIGHT_FR, left: PART.UPRIGHT_FL };
const REAR = { tyre: PKG.tyreR, s: PKG.sRear, half: PKG.halfTrackR, disc: { r1: 186, r0: 122, thick: 32, a: 26 }, face: { hub: 40, rim: 126 }, caliper: [-32, 28], reach: 56, right: PART.UPRIGHT_RR, left: PART.UPRIGHT_RL };
const FLANGE = 243, LIP = 137;                 // radius of the rim's edge and its half width

// ---- What turns -------------------------------------------------------------------------------------------------------------------

function addTyre(mesh, { tyre }) {
  const R = tyre.radius * 1000, W = tyre.width * 500;
  // From the bead outside over the tread to the bead inside. The wall bulges a little past the rim and is ringed by a mould line.
  const half = [[FLANGE - 2, LIP - 1], [FLANGE + 9, W - 7, 16, 3], [FLANGE + 40, W, 70, 4], [R - 30, W - 5, 70, 4], [R - 3.5, W - 25, 24, 6]];
  const rows = section([...half, [R, 0, 1800, 4], ...half.toReversed().map(([r, a, ...round]) => [r, -a, ...round])]).map(q => ({ ...q, nr: -q.nr, na: -q.na, ...(q.sharp && { sharp: q.sharp.map(x => -x) }) }));
  turn(mesh, rows, evenly(96), { zone: TYRE, ao: q => clamp(.62 + .38 * (q.r - FLANGE) / 60, .55, 1) });
  // Two bands of colour on the wall.
  for (const from of [28, 208]) band(mesh, from * RAD, (from + 58) * RAD, 24, [[FLANGE + 33, W - .1], [FLANGE + 41, W + .35], [FLANGE + 49, W - .15]].map(([r, a]) => [r, a + .5]), SWITCH_YELLOW);
}
// A strip of a turned surface between two angles, rows of [r, a].
function band(mesh, from, to, steps, rows, zone, ao = .9) {
  let last;
  for (const phi of linspace(from, to, steps + 1)) {
    const ids = rows.map(([r, a], i) => { const p = rows[Math.max(0, i - 1)], q = rows[Math.min(rows.length - 1, i + 1)], nr = -(q[1] - p[1]), na = q[0] - p[0], sign = na < 0 ? -1 : 1; return mesh.v(polar(r, phi, a), [sign * nr * Math.cos(phi), sign * na, sign * nr * Math.sin(phi)], zone, ao); });
    if (last) for (let i = 1; i < ids.length; i++) mesh.quad(last[i - 1], last[i], ids[i], ids[i - 1]);
    last = ids;
  }
}

function addRim(mesh, { face }) {
  const outward = rows => rows.map(q => ({ ...q, nr: -q.nr, na: -q.na, ...(q.sharp && { sharp: q.sharp.map(x => -x) }) }));
  // Barrel: the well seen from outside, and the back seen past the brake.
  turn(mesh, section([[214, -LIP + 6], [214, face.rim - 26], [221, face.rim - 6, 6, 2], [226, LIP - 16, 8, 2], [236, LIP - 9, 5, 2], [238.5, LIP - 3, 3, 2], [FLANGE, LIP, 2, 2], [FLANGE + .5, LIP - 7]]), evenly(72), { zone: METAL, ao: q => (q.a > 80 ? .85 : .45) });
  turn(mesh, outward(section([[219, -LIP + 6], [220, 0], [224, face.rim - 24]])), evenly(48), { zone: METAL, ao: .5 });
  // Ten blades in five pairs. A blade runs from the hub's edge to the barrel; its face dips towards the hub.
  const blade = (phi0, side) => {
    const rings = linspace(0, 1, 9).map(x => {
      const r = lerp(56, 220, x), phi = phi0 + side * lerp(.235, .165, x ** .8), top = lerp(face.hub, face.rim, 1 - (1 - x) ** 1.7) - 3 * Math.sin(Math.PI * x), w = lerp(15, 12.5, x) + 6 * sstep(.84, 1, x) + 3 * sstep(.16, 0, x), deep = lerp(38, 28, x);
      const c = Math.cos(phi), s = Math.sin(phi), at = (across, a) => [r * c - across * s, a, r * s + across * c];
      return [at(-w, top - 7), at(-w + 2.2, top - 1.2), at(-w * .45, top), at(w * .45, top), at(w - 2.2, top - 1.2), at(w, top - 7), at(w * .62, top - deep), at(-w * .62, top - deep)];
    });
    loft(mesh, rings, ALLOY, .92, false);
  };
  for (const phi of evenly(5)) for (const side of [-1, 1]) blade(phi + Math.PI / 2, side);
  // Hub, nut and its lock.
  turn(mesh, section([[0, face.hub + 25], [21, face.hub + 25], [21, face.hub + 34, 1.5, 1], [27, face.hub + 34, 2, 1], [30, face.hub + 22, 2, 1], [42, face.hub + 18, 3, 2], [44, face.hub + 4], [70, face.hub + 2, 5, 2], [80, face.hub - 9, 4, 2], [82, face.hub - 44]]), evenly(40), { zone: METAL, ao: .8 });
  turn(mesh, section([[27.4, face.hub + 34.4], [30.4, face.hub + 22.4], [42.3, face.hub + 18.5, 3, 2], [44.5, face.hub + 4]]), evenly(40), { zone: SWITCH_BLUE, ao: .9 });
  turn(mesh, section([[0, face.hub + 25.5], [20.5, face.hub + 25.5]]), evenly(16), { zone: MACHINED, ao: .7 });
}

function addDisc(mesh, { disc: { r0, r1, thick, a } }) {
  const h = thick / 2, gap = 7;
  const plateRows = side => section(side > 0 ? [[r1, a + gap], [r1, a + h, 1.5, 1], [r0, a + h, 1.5, 1], [r0, a + gap]].toReversed() : [[r1, a - gap], [r1, a - h, 1.5, 1], [r0, a - h, 1.5, 1], [r0, a - gap]]);
  for (const side of [1, -1]) turn(mesh, plateRows(side), evenly(60), { zone: DISC, ao: .8 });
  // Vanes between the two plates, seen from the edge.
  const dark = welder(mesh, DISC);
  for (const phi of evenly(48)) { const at = (r, lag, x) => polar(r, phi + lag, a + x), q = [at(r1 - 1, 0, -gap), at(r1 - 1, 0, gap), at(r0 + 4, .16, gap), at(r0 + 4, .16, -gap)]; for (const s of [1, -1]) mesh.quad(...q.map(p => dark(p, [-s * Math.sin(phi), 0, s * Math.cos(phi)], .35))); }
  // The bell that carries it, and the grooves on its face.
  turn(mesh, section([[60, a + h + 14], [92, a + h + 14, 6, 2], [104, a + h - 4, 5, 2], [r0 + 6, a + h - 8]]), evenly(40), { zone: METAL, ao: .55 });
  for (const phi of evenly(8)) { const mid = x => phi + .22 * x, w = 1.3, ids = linspace(0, 1, 6).map(x => { const r = lerp(r0 + 6, r1 - 6, x); return [-1, 1].map(s => mesh.v(polar(r, mid(x) + s * w / r, a + h + .25), [0, 1, 0], TRIM, .35)); }); for (let i = 1; i < ids.length; i++) mesh.quad(ids[i - 1][0], ids[i - 1][1], ids[i][1], ids[i][0]); }
}

function buildWheel(isRear) {
  const mesh = new CarMesh(), corner = isRear ? REAR : FRONT;
  addTyre(mesh, corner); addRim(mesh, corner); addDisc(mesh, corner);
  return mesh.build();
}

// ---- What stays ----------------------------------------------------------------------------------------------------------------------

// Draws a part built round the hub on both corners of an axle.
function mount(mesh, corner, build) {
  onBothSides(mesh, corner.right, corner.left, () => {
    const start = 3 * mesh.vertexCount;
    build();
    for (let i = start; i < mesh.p.length; i += 3) { mesh.p[i] += corner.half; mesh.p[i + 1] += corner.tyre.radius; mesh.p[i + 2] += corner.s; }
  });
}
// A six-piston caliper: a bridge over the disc with round edges and a window for the pads.
function addCaliper(mesh, { disc: { r1, thick, a }, caliper: [from, to], reach }) {
  const h = thick / 2, cheek = h + 34, ring = r => { const outer = r1 + 15; return [[r1 - reach, h + 3], [r1 - reach + 3, cheek - 6], [r1 - reach + 10, cheek], [outer - 14, cheek], [outer - 4, cheek - 5], [outer, cheek - 15], [outer, -cheek + 15], [outer - 4, -cheek + 5], [outer - 14, -cheek], [r1 - reach + 10, -cheek], [r1 - reach + 3, -cheek + 6], [r1 - reach, -h - 3], [r1 + 4, -h - 3], [r1 + 4, h + 3]].map(([x, y]) => [x * r, y]); };
  const rings = [0, .04, .12, .35, .65, .88, .96, 1].map(x => { const phi = lerp(from, to, x) * RAD, end = Math.min(x, 1 - x), k = end < .02 ? .965 : end < .08 ? .99 : 1; return ring(k).map(([r, y]) => polar(r, phi, a + y * (end < .02 ? .9 : 1)).map(v => v / MM)); });
  loft(mesh, rings, ZONE.SWITCH_RED, .75);
}
function addUpright(mesh, { disc: { a, thick } }) {
  const back = a - thick / 2 - 26;
  turn(mesh, section([[20, back], [70, back, 4, 2], [74, back - 14, 5, 2], [58, back - 40, 5, 2], [22, back - 46]]).map(q => ({ ...q, nr: -q.nr, na: -q.na, ...(q.sharp && { sharp: q.sharp.map(x => -x) }) })), evenly(28), { zone: METAL, ao: .4 });
}
// Wishbones, damper link and shaft, in the dark of the wheel house.
function addLinks(mesh, corner, rear) {
  const { s, half, tyre } = corner, inner = rear ? .40 : .50, w = half - .10, hub = tyre.radius, link = (a, b, r, zone = METAL) => mesh.mirrored(() => tube(mesh, [a, b].map(p => vScale(p, 1000)), r, zone, .45, 10));
  for (const [h, spread] of [[hub + .13, .13], [hub - .13, .17]]) for (const d of [-1, 1]) link([s + d * spread, inner, h - .02], [s, w, h], 11);
  link([s + (rear ? .10 : -.10), inner, hub], [s + (rear ? .12 : -.12), w, hub], 9);
  link([s + .02, rear ? .34 : .50, hub + (rear ? .20 : .14)], [s + .02, w - .06, hub - .10], 13);
  if (rear) link([s, .2, hub], [s, w, hub], 18);
}

// The wheel house: a tub over the wheel, closed towards the middle of the car.
const HOUSE = { front: { r: .392, h: .352, open: [-1.535, -1.095, .700, .872], low: .188, wall: .60, reach: 1.0 }, rear: { r: .408, h: .368, low: .17, aft: .350, wall: .60, reach: 1.0 } };
function addHouse(mesh, corner, { r, h, wall, low, aft = low, open }, edge, roof) {
  const { s } = corner, angles = [...linspace(-30, 150, 31), ...linspace(150, 168, open ? 25 : 4).slice(1), ...linspace(168, 210, 8).slice(1)].map(a => a * RAD), at = (phi, w, under = .006, foot = low) => [s + r * Math.cos(phi), w, Math.max(foot, Math.min(h + r * Math.sin(phi), Math.sin(phi) > .5 ? roof(s + r * Math.cos(phi), w) - under : 9))];
  const ws = linspace(0, 1, 13), vent = i => open && open[0] < s + r * Math.cos(angles[i]) && open[1] > s + r * Math.cos(angles[i - 1]) && Math.sin(angles[i]) > 0;      // under the louvres the tub is open
  mesh.mirrored(() => {
    const rows = angles.map(phi => ws.map(x => { const p = at(phi, lerp(wall + .02, edge(phi), x), x === 1 ? .0005 : .006, Math.cos(phi) > 0 ? aft : low); return mesh.v(p, [-Math.cos(phi), 0, -Math.sin(phi)], TRIM, .12 + .25 * x); }));
    const across = (i, j) => lerp(wall + .02, edge(angles[i]), ws[j]), out = (i, j) => vent(i) && across(i, j) > open[2] && across(i, j) < open[3];
    // a collar from the edge of that opening up to the skin
    const collar = (a, b, n) => { const foot = [a, b].map(([i, j]) => at(angles[i], across(i, j))), top = foot.map(([s, w, h]) => [s, w, Math.max(h, roof(s, w) - .002)]); mesh.quad(...[foot[0], foot[1], top[1], top[0]].map(p => mesh.v(p, n, TRIM, .12))); };
    for (let i = 1; i < rows.length; i++) for (let j = 1; j < rows[i].length; j++) {
      if (!out(i, j)) { mesh.quad(rows[i - 1][j - 1], rows[i - 1][j], rows[i][j], rows[i][j - 1]); continue; }
      if (!out(i, j - 1)) collar([i - 1, j - 1], [i, j - 1], [0, 1, 0]);
      if (!out(i, j + 1)) collar([i - 1, j], [i, j], [0, -1, 0]);
      if (!out(i - 1, j)) collar([i - 1, j - 1], [i - 1, j], [-1, 0, 0]);
      if (!out(i + 1, j)) collar([i, j - 1], [i, j], [1, 0, 0]);
    }
    const side = angles.map(phi => mesh.v(at(phi, wall), [0, 1, 0], TRIM, .12)), hub = mesh.v([s, wall, h], [0, 1, 0], TRIM, .12), round = angles.map(phi => mesh.v(at(phi, wall + .02), [0, 1, 0], TRIM, .12));
    mesh.tri(hub, side.at(-1), side[0]); for (let i = 1; i < side.length; i++) { mesh.tri(hub, side[i - 1], side[i]); mesh.quad(side[i - 1], side[i], round[i], round[i - 1]); }
  });
}
// How far out the tub reaches, just inside the skin, at each angle round the wheel.
function addWheelHouses(mesh, skinWidth, roof) {
  const reach = (corner, { r, h }) => phi => { const s = corner.s + r * Math.cos(phi), z = h + r * Math.sin(phi); return skinWidth(s, z) - .0005; };
  addHouse(mesh, FRONT, HOUSE.front, reach(FRONT, HOUSE.front), roof); addHouse(mesh, REAR, HOUSE.rear, reach(REAR, HOUSE.rear), roof);
}
function addBrakes(mesh) {
  for (const corner of [FRONT, REAR]) { mount(mesh, corner, () => { addCaliper(mesh, corner); addUpright(mesh, corner); }); addLinks(mesh, corner, corner === REAR); }
}
// Both wheels in place, for pictures and the wind tunnel.
function addWheelsInPlace(mesh, zoneParts = [0, 0]) {
  [FRONT, REAR].forEach((corner, i) => { const before = mesh.curPart; mesh.curPart = zoneParts[i]; mesh.mirrored(() => { const start = 3 * mesh.vertexCount; addTyre(mesh, corner); addRim(mesh, corner); addDisc(mesh, corner); for (let k = start; k < mesh.p.length; k += 3) { mesh.p[k] += corner.half; mesh.p[k + 1] += corner.tyre.radius; mesh.p[k + 2] += corner.s; } }); mesh.curPart = before; });
}
void [circle, vAdd, vCross, vNorm, vSub, CARBON];

export { addBrakes, addWheelHouses, addWheelsInPlace, band, buildWheel };
