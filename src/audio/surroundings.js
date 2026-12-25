// What stands round a circuit and throws sound back, by lap position: the fronts of the stands and buildings behind the barriers,
// and the bridges over the road. From the plans the circuit is built from, so an echo comes from where its wall is seen.
//   surroundings(track).at(s, d, out): for a car at lap position s, d metres left of the centre line,
//   out.faceL, faceR: metres to the front on each side; faceGL, faceGR: how much of the sound it returns (0: open ground);
//   out.over: 1 under a bridge; out.crowd: 1 beside a stand, 0 from 60 m on
import { frameAt, venueStands } from '../world/trackside/placing.js';
import { prepareFootprint, trackCoords } from '../world/trackside/footprints.js';
import { clamp } from '../core/math.js';

const CELL = 4, REACH = 60;
// The share of the pressure returned (estimates): seats and people take most of what falls on them, the roof and the glass over
// them give some back; a pit building is glass and cladding over open garages; a house wall is hard.
const STAND = 0.4, PITS = 0.65, WALL = 0.7;

function surroundings(track) {
  if (track._surroundings?.planned === track.planned) return track._surroundings.map;
  const n = Math.ceil(track.length / CELL), row = () => new Float32Array(n), cell = (s) => Math.floor(track.wrapS(s) / CELL) % n;
  const face = [row().fill(REACH), row().fill(REACH)], back = [row(), row()], over = row(), crowd = row();
  // a straight front from a to b (world x, z)
  const front = (a, b, share, people) => {
    const m = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2) || 1;
    for (let k = 0; k <= m; k++) {
      const { s, d } = trackCoords(track, a[0] + (b[0] - a[0]) * k / m, a[1] + (b[1] - a[1]) * k / m), i = cell(s), side = d > 0 ? 0 : 1;
      if (Math.abs(d) < face[side][i]) { face[side][i] = Math.abs(d); back[side][i] = share; }
      if (people) for (let j = -REACH / CELL; j <= REACH / CELL; j++) { const c = (i + j + n) % n; crowd[c] = Math.max(crowd[c], (1 - Math.abs(j) * CELL / REACH) * clamp(2 - Math.abs(d) / 30, 0, 1)); }
    }
  };
  const V = track.def.venue, F = track.surveyRoad?.garage;
  for (const { B } of venueStands(track)) for (let k = 0; k < B.nb; k++) front([B.st[k].x, B.st[k].z], [B.st[k + 1].x, B.st[k + 1].z], STAND, true);
  if (F) front([F.x, F.z], [F.x + F.tx * F.length, F.z + F.tz * F.length], PITS);
  else if (V.pits) { const P = frameAt(track, 0, true), at = (a) => [P.x + P.tx * a + P.lx * 27, P.z + P.tz * a + P.lz * 27]; front(at(V.pits.a0), at(V.pits.a1), PITS); }
  for (const b of V.footprintBuildings || []) {
    const P = prepareFootprint(track, b.pts), w = P?.poly.map(([u, dd]) => P.world(u, dd)) ?? [];
    w.forEach((p, i) => { const q = w[(i + 1) % w.length]; front([p[0], p[2]], [q[0], q[2]], WALL); });
  }
  for (const [ref] of V.bridges || []) for (let x = -8; x <= 8; x += CELL / 2) { const i = cell(track.sOf(ref) + x); over[i] = Math.max(over[i], clamp((9 - Math.abs(x)) / 6, 0, 1)); }
  // the ends of a front: its distance holds a little beyond it, while what it returns fades
  for (const side of [0, 1]) {
    const d0 = face[side].slice(), b0 = back[side].slice();
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = -3; j <= 3; j++) { const c = (i + j + n) % n; sum += b0[c]; if (!b0[i] && b0[c]) face[side][i] = Math.min(face[side][i], d0[c]); }
      back[side][i] = sum / 7;
    }
  }
  const map = {
    at(s, d, out = {}) {
      const x = track.wrapS(s) / CELL - 0.5, i = Math.floor(x), u = x - i, a = (i + n) % n, b = (i + 1) % n, mid = (A) => A[a] + (A[b] - A[a]) * u;
      out.faceL = mid(face[0]) - d; out.faceR = mid(face[1]) + d; out.faceGL = mid(back[0]); out.faceGR = mid(back[1]);
      out.over = mid(over); out.crowd = mid(crowd);
      return out;
    },
  };
  track._surroundings = { planned: track.planned, map };
  return map;
}

export { surroundings };
