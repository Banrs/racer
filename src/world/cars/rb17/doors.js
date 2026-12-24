// The butterfly doors: the axis they turn about, and the plan of the painted hinge on the sill. Shapes from 005 and 012 (closed),
// 015 and 016 (open). Car frame [s aft, w right, h up] in metres.
import { PKG, greenhouseEdge } from './package.js';
import { emitRod, linspace, vAdd, vNorm, vSub } from './cad.js';

// The axis runs between the leading ends of the door's two recessed leaves.
const FOOT = [-.839, .490, .672], HEAD = [-.682, .209, .958], AXIS = vNorm(vSub(HEAD, FOOT));
const TRAVEL = 96 * Math.PI / 180;

// A short journal at each end of the axis, from one distance along it to another. Both end inside the skin, so that the leading ends
// of the leaves turn in their sockets.
function addDoorJournals(mesh, zone) {
  for (const [origin, from, to, radius] of [[FOOT, -.016, -.005, .00165], [HEAD, -.005, .0006, .0014]]) {
    emitRod(mesh, origin, vAdd(origin, AXIS), [[from, radius], [to, radius]], { nSect: 12, zone, ao: .42 });
  }
}

// Moving part of the car for the door on one side (-1 left, 1 right), in the game's frame [w, h, s].
function doorHinge(side) {
  const left = side < 0;
  return {
    part: left ? PKG.PART.DOOR_L : PKG.PART.DOOR_R,
    channel: left ? 'door' : 'passengerDoor',
    pivot: [side * FOOT[1], FOOT[2], FOOT[0]],
    axis: [side * AXIS[1], AXIS[2], AXIS[0]], angle: [0, side * TRAVEL],
  };
}

// Gives every vertex from `start` on to the door on its side of the car.
function doorPair(mesh, start) {
  for (let i = start; i < mesh.vertexCount; i++) {
    mesh.part[i] = mesh.p[i * 3] < 0 ? PKG.PART.DOOR_L : PKG.PART.DOOR_R;
  }
}

// ---- Painted hinge ----------------------------------------------------------------------------------

// Seen from above the hinge and its pocket are the same bar with round corners, which follows the sill across the joint of the
// bonnet and leaves it by DRIFT towards its rear end. Its ends slant forward by SLANT for every metre outboard. Measured across the sill in
// 002, 005 and 012: the middle of its inner cut lies 9.1 mm outboard of the painted edge at s -835 and 10.3 at -660, that of the outer one
// 31.1 and 31.4, those of its ends at -851 and -632.
const HINGE = { front: -.8525, back: -.6297, half: .01185, corner: .008 }, SLANT = .24, DRIFT = .0043;
const heelEnd = -.702;
const middle = s => greenhouseEdge(s).w + .0205 + DRIFT * (s + .7475);
const place = (s, out) => [s - SLANT * out, middle(s) + out];

// One end from the inboard side to the outboard one, `inset` metres inside the hinge's edge.
function hingeEnd(aft, inset) {
  const { front, back, half, corner } = HINGE, radius = corner - inset, s = aft ? back - corner : front + corner, sign = aft ? 1 : -1;
  const quarter = side => linspace(0, Math.PI / 2, 7).map(a => place(s + sign * radius * Math.cos(a), side * (half - corner + radius * Math.sin(a))));
  return [...quarter(-1).reverse(), ...quarter(1)];
}

// Closed outline [s, w]. Both sides have the same stations.
function hingeOutline(inset) {
  const { front, back, half, corner } = HINGE;
  const side = sign => linspace(front + corner, back - corner, 23).slice(1, -1).map(s => place(s, sign * (half - inset)));
  return [...hingeEnd(false, inset).reverse(), ...side(-1), ...hingeEnd(true, inset), ...side(1).reverse()];
}

export { addDoorJournals, doorHinge, doorPair, heelEnd, hingeOutline };
