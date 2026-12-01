// Spectators: geometry shared by every stand. The crowd has two levels of detail (see CROWD_LOD in static.js):
// one figure quad per seat near the camera (SM.PERSON) and one card per row far away (SM.FIGURE). Both carry the
// same seat index and row tint, and the static shader decides from those who sits where and what they wear.
import { SM } from '../../render/static.js';

// One spectator quad for the seat at p (on the tread), facing n (unit, horizontal). All four corners sit at the
// seat (the top pair 2 m up, for the bounding box); the vertex shader stands the figure up toward the viewer.
// id: [row id / 255, row fraction 0 front .. 1 top, seats per row / 4080] as for the seat cards.
function addPerson(mb, p, n, seat, id) {
  const m = SM.PERSON / 255;
  const v = (y, ny) => mb.vertex(p[0], p[1] + y, p[2], n[0], ny, n[2], seat, 0, id[0], id[1], id[2], m);
  const i0 = v(0, -0.5), i1 = v(0, 0.5), i2 = v(2, 1), i3 = v(2, -1);
  mb.tri(i0, i1, i2); mb.tri(i0, i2, i3);
}

// Spectators for the whole seats between seat coordinates s0..s1 of a row; at(s) gives the world point of seat
// coordinate s on the row's figure line.
function addPeople(mb, s0, s1, at, n, id) {
  for (let i = Math.ceil(s0 - 1e-4); i + 1 <= s1 + 1e-4; i++) addPerson(mb, at(i + 0.5), n, i, id);
}

export { addPeople };
