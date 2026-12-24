// Brakes and uprights of the RB17. Disc and caliper sit inside a closed carbon drum.
// Views 003 and 004 show its woven lid close behind the front spokes: a dished ring of 186 mm radius about 97 mm
// outboard of the hub, with a cover 20 mm high over the caliper. The rear lid shows only as a dark cone in 004 and 006,
// so its depth there is an estimate. Millimetres in the frame of wheelLathe.js, on the right-hand side of the car.
import { ZONE } from '../../carslot.js';
import { emitRod, emitSweep, linspace, vNorm } from './cad.js';
import { PKG, SUSP_PTS } from './package.js';
import { MM, evenly, onBothSides, polar, section, turn, welder } from './wheelLathe.js';

const RAD = Math.PI / 180;
const FRONT = {
  tyre: PKG.tyreF, disc: PKG.brakeF, joints: SUSP_PTS.front, track: PKG.halfTrackF, s: PKG.sFront, right: PKG.PART.UPRIGHT_FR, left: PKG.PART.UPRIGHT_FL,
  // From the bore of the lid over its cone and rounded edge to the skin, which fills the bore of the rim, and the back
  // plate. The skin ends in a flange behind the narrowest part of the rim: in view 004 nothing shines through there.
  drum: [[90, 52], [124, 55], [126, 80, 2], [150, 93, 6], [178, 99.5, 8], [186, 98, 7, 3], [188, 86], [207, 34], [211, -99], [214.3, -104], [214.3, -107], [209.4, -107], [208, -68], [96, -66]],
  shade: { lid: .42, cover: .62, groove: .3 },
  // The cover ends in a flat edge `x` behind the axle. Level, lower end in degrees from aft, and outer radius.
  cover: { x: 105, a: 106, from: -36, r: 185.5 },
  caliper: [-32, 48],
};
const REAR = {
  tyre: PKG.tyreR, disc: PKG.brakeR, joints: SUSP_PTS.rear, track: PKG.halfTrackR, s: PKG.sRear,
  right: PKG.PART.UPRIGHT_RR, left: PKG.PART.UPRIGHT_RL,
  drum: [[92, 32], [129, 35], [131, 57, 2], [153, 71, 6], [178, 76, 8], [186, 74.5, 7, 3], [188, 62], [205, 20], [209.1, -98], [212.3, -103], [212.3, -106], [207.5, -106], [206, -64], [92, -62]],
  shade: { lid: .2, groove: .12 },
  caliper: [150, 220],
};

// Build in the frame of the wheel, set the parts on the hub with its camber and mirror them to the left.
function mount(mesh, { tyre, track, s, right, left }, build) {
  onBothSides(mesh, right, left, () => {
    const start = 3 * mesh.vertexCount, cos = Math.cos(tyre.camber), sin = -Math.sin(tyre.camber);
    build();
    for (let i = start; i < mesh.p.length; i += 3) {
      const [x, y] = mesh.p.slice(i, i + 2), [nx, ny] = mesh.n.slice(i, i + 2);
      mesh.p[i] = track + cos * x - sin * y;
      mesh.p[i + 1] = tyre.loadedH + sin * x + cos * y;
      mesh.p[i + 2] += s;
      mesh.n[i] = cos * nx - sin * ny;
      mesh.n[i + 1] = sin * nx + cos * ny;
    }
  });
}

// A point of the car seen from the wheel: [aft, along the axle, up].
function onWheel([s, w, h], corner) {
  const cos = Math.cos(corner.tyre.camber), sin = -Math.sin(corner.tyre.camber), x = w - corner.track, y = h - corner.tyre.loadedH;
  return [s - corner.s, cos * x + sin * y, cos * y - sin * x].map(v => v / MM);
}

// Disc, bell and hub turn with the wheel. The drum hides them, so they carry no vents.
function addDisc(mesh, isRear) {
  const { outerR, innerR, thick, wOffset } = (isRear ? REAR : FRONT).disc;
  const [r0, r1, half, a] = [innerR, outerR, thick / 2, -wOffset].map(v => v / MM);
  turn(mesh, section([[r0, a + half], [r1, a + half], [r1, a - half], [r0, a - half], [r0, a + half]]), evenly(18), { zone: ZONE.DISC, ao: .6 });
  turn(mesh, section([[0, a + 50], [56, a + 50], [58, a + 38], [78, a + 38], [r0 + 1, a + 6]]), evenly(18), { zone: ZONE.METAL, ao: .5 });
}

function drum(mesh, { drum: rows, shade, cover }) {
  const vertex = welder(mesh, ZONE.CARBON), [, , [grooveR, grooveA]] = rows, lit = rows[4][1] - 12;
  turn(mesh, section(rows), evenly(48), { ao: row => row.r > grooveR + 1 && row.a > lit ? shade.lid : shade.groove, vertex });
  if (cover) drumCover(mesh, cover, grooveA, shade, vertex);
}

// Outline of the cover, drawn in by `inset`: up along the outer edge of the lid, then down the flat edge. Points [aft, up].
function coverOutline({ x, from, r }, inset) {
  const flat = x + inset, reach = r - inset, bottom = from * RAD + inset / reach;
  const arc = linspace(bottom, Math.acos(flat / reach), 9).map(phi => [reach * Math.cos(phi), reach * Math.sin(phi)]);
  return [...arc, [flat, 40], [flat, flat * Math.tan(bottom)]];
}

// The cover stands in the groove of the lid. Its wall turns into the flat top by a small rounded edge.
function drumCover(mesh, cover, groove, shade, vertex) {
  const ring = (inset, level, tilt) => coverOutline(cover, inset).map(([x, y], i, all) => {
    const [px, py] = all.at(i - 1), [qx, qy] = all[(i + 1) % all.length], [nx, , ny] = vNorm([qy - py, 0, px - qx]);
    const n = [nx * Math.cos(tilt), Math.sin(tilt), ny * Math.cos(tilt)];
    return vertex([x * MM, level * MM, y * MM], n, level > groove + 10 ? shade.cover : shade.groove);
  });
  const top = cover.a, rings = [ring(0, groove - 4, 0), ring(0, top - 3, 0), ring(1, top - .9, Math.PI / 4), ring(3.2, top, Math.PI / 2)];
  for (let j = 1; j < rings.length; j++) rings[j].forEach((_, i, { length }) => {
    const next = (i + 1) % length;
    mesh.quad(rings[j - 1][i], rings[j - 1][next], rings[j][next], rings[j][i]);
  });
  const face = rings.at(-1);
  for (let i = 2; i < face.length; i++) mesh.tri(face[0], face[i - 1], face[i]);
}

// One bridge section over the edge of the disc, 3.2 mm clear of its faces, along the arc of the caliper.
function caliper(mesh, { disc, caliper: [from, to] }) {
  const [r0, r1, half, a] = [disc.innerR, disc.outerR, disc.thick / 2, -disc.wOffset].map(v => v / MM);
  const inner = Math.max(r0 + 8, r1 - 64), face = half + 3.2, cheek = face + 23;
  const ring = [[inner, face], [inner, cheek], [r1 + 13, cheek], [r1 + 13, -cheek], [inner, -cheek], [inner, -face], [r1 + 4, -face], [r1 + 4, face]];
  const metal = welder(mesh, ZONE.METAL), angles = linspace(from * RAD, to * RAD, 7);
  const put = ([r, level], phi, n) => metal(polar(r, phi, a + level), n, .5);
  ring.forEach((p, k) => {
    const q = ring[(k + 1) % ring.length], out = p[1] - q[1], along = q[0] - p[0];
    const at = (corner, phi) => put(corner, phi, [out * Math.cos(phi), along, out * Math.sin(phi)]);
    for (let i = 1; i < angles.length; i++) mesh.quad(at(p, angles[i - 1]), at(q, angles[i - 1]), at(q, angles[i]), at(p, angles[i]));
  });
  const plates = [[0, 1, 2, 7], [7, 2, 3, 6], [6, 3, 4, 5]];   // corners of the section, which fill either end
  for (const [phi, sign] of [[angles[0], 1], [angles.at(-1), -1]])
    for (const plate of plates) mesh.quad(...plate.map(k => put(ring[k], phi, [sign * Math.sin(phi), 0, -sign * Math.cos(phi)])));
}

// Bearing carrier with an arm to every ball joint of the suspension, which turns in a boss at its end.
function upright(mesh, corner) {
  const { disc, joints } = corner, outer = -(disc.wOffset + disc.thick / 2) / MM - 9, inner = outer - 38;
  turn(mesh, section([[56, outer], [60, outer - 19, 40], [56, inner], [24, inner]]), evenly(24), { zone: ZONE.METAL, ao: .6 });
  const arms = [[joints.upperOut, 14], [joints.lowerOut, 14], [joints.pushOut, 12], [joints.toeLinkOut ?? joints.trackRodOut, 12]];
  for (const [joint, r] of arms) uprightArm(mesh, onWheel(joint, corner), r, outer - 27, inner - 2);
}

// An arm from the carrier at the level `root` to a joint at [aft, along the axle, up]. It ends no further out than `limit`.
function uprightArm(mesh, [x, w, y], r, root, limit) {
  const reach = Math.hypot(x, y), a = Math.min(w, limit), at = p => p.map(v => v * MM);
  const oval = (t, phi) => { const size = 1.6 - .6 * t; return [size * .8 * r * MM * Math.cos(phi), size * r * MM * Math.sin(phi)]; };
  emitSweep(mesh, [[46 * x / reach, root, 46 * y / reach], [x, a, y]].map(at), oval,
    { nSect: 8, zone: ZONE.METAL, ao: .7, tapered: true, mirror: false, refUp: [0, 1, 0], capStart: false, capEnd: false });
  emitRod(mesh, at([x, a - 13, y]), at([x, a + 7, y]), [[0, 13.5 * MM], [1, 13.5 * MM]], { nSect: 10, zone: ZONE.ALLOY, ao: .85, mirror: false, refUp: [1, 0, 0] });
}

function addBrakes(mesh, isRear) {
  const corner = isRear ? REAR : FRONT;
  mount(mesh, corner, () => {
    drum(mesh, corner);
    caliper(mesh, corner);
    upright(mesh, corner);
  });
}

export { addDisc, addBrakes };
