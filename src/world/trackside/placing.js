// Where the venue's buildings stand: plain math shared by the terrain, which levels and paves the ground for them, and by
// the code that builds them.
import { cornerKind, KINDS, planGrandstands, straightStand } from './grandstands.js';

function stadiumAt(track, s) {
  const zone = track.def.venue.stadium;
  if (!zone) return false;
  const distance = track.deltaS(0,s);
  return distance >= zone.start && distance <= zone.end;
}

// The venues of the 2030s: permanent circuits rebuilt for the decade (roofs over the stands, boards that are
// displays, marshal posts with light panels). Out on the Nordschleife the boards are printed and the flags are cloth.
function modernVenue(track, s = 0) { return !track.surveyRoad || stadiumAt(track, s); }

// How far a point stands inside the barrier the cars meet (the nearest projection, as track.surface()), m.
function insideBarrier(track, x, z, o = {}) {
  track.locate(x, z, -1, o);
  const w = track.wall[o.d >= 0 ? 0 : 1], b = (o.i + 1) % track.n;
  return w[o.i] + (w[b] - w[o.i]) * o.u - Math.abs(o.d);
}
// Frame at track position s (metres); mirror = true makes +l point to the right of the direction of travel.
function frameAt(track, s, mirror = false) {
  const f = track.frame(track.wrapS(s), {});
  return { x: f.x, y: f.y, z: f.z, tx: f.tx, tz: f.tz, lx: mirror ? -f.lx : f.lx, lz: mirror ? -f.lz : f.lz, hw: f.hw };
}
// Frame moved sideways / along so structures can be laid out from their own origin.
const shift = (F, a, l, h = 0) => ({ ...F, x: F.x + F.tx * a + F.lx * l, y: F.y + h, z: F.z + F.tz * a + F.lz * l });
// On the inside of a tight corner a point offset along its own station's normal can project onto a neighbouring
// station whose barrier is further out, and so stand in the run-off. Pushes F along +l until every footprint sample
// [a, l, clear] is at least `clear` metres behind the barrier the cars meet. Returns the frame, the outward shift and
// whether it got clear.
function clearBarrier(track, F, pts) {
  const o = {};
  let shifted = 0;
  for (let pass = 0; pass < 8; pass++) {
    let intrusion = -Infinity;
    for (const [a, l, clear] of pts) intrusion = Math.max(intrusion, insideBarrier(track, F.x + a * F.tx + l * F.lx, F.z + a * F.tz + l * F.lz, o) + clear);
    if (intrusion < 0.005) return { F, shift: shifted, ok: true };
    F = shift(F, 0, intrusion + 0.05, 0);
    shifted += intrusion + 0.05;
  }
  return { F, shift: shifted, ok: false };
}

// A corner stand `gap` metres behind the barrier line: at the venues of the 2030s a permanent stand under a roof (see
// cornerKind in grandstands.js) where it has ten rows or more, otherwise an open one. Null where it does not fit.
function cornerStand(track, s, side, gap, length, rows, along = 0) {
  const K = KINDS[rows] || cornerKind(rows, modernVenue(track, s) && rows >= 10);
  const wall = track.wall[side][track.nearestIndex(s)];
  let F = shift(frameAt(track, s, side === 1), along, wall + gap, 0);
  F.y = track.toWorld(s, (side === 0 ? 1 : -1) * (wall + gap))[1];
  // A long, straight stand can clear the wall at its centre and cross the run-off at its ends (END: its end leg and
  // stair stand out past the last bay).
  const END = 5, pts = [], count = Math.ceil(length / 2);
  for (let i = 0; i <= count; i++) for (const l of [0, K.depth / 2, K.depth]) pts.push([(length + 2 * END) * (i / count - 0.5), l, track.surveyRoad ? gap : 0.6]);
  const clear = clearBarrier(track, F, pts);
  if (!clear.ok) return null;
  F = clear.F;
  if (track.surveyRoad) {
    // A stand between two roads must clear both over its entire depth.
    for (let i = 0; i <= count; i++) for (let d = 0; d <= K.depth + 1; d += 2) {
      const a = length * (i / count - 0.5);
      if (track.surveyRoad.pitAt(F.x + F.tx * a + F.lx * d, F.z + F.tz * a + F.lz * d, null, 2)) return null;
    }
    const contact = {};
    const ground = (a) => { track.surveyRoad.land(F.x + a * F.tx, F.z + a * F.tz, contact); return contact.y; };
    const from = ground(-length / 2), to = ground(length / 2);
    F.y = (from + to) / 2; F.gy = (to - from) / length;
  }
  const B = straightStand(F, -length / 2, length / 2, 0, K, 'stand', side ? -1 : 1);
  if (stadiumAt(track, s)) B.venue = track.id;
  const r = K.depth / 2 + 7, n = Math.ceil(length / r), keep = [];
  for (let i = 0; i <= n; i++) { const a = length * (i / n - 0.5); keep.push([F.x + F.tx * a + F.lx * K.depth / 2, F.z + F.tz * a + F.lz * K.depth / 2, r]); }
  return { B, seed: (((s | 0) % 97) + 97) % 97, lit: !!B.venue, clear: keep };
}

// Every stand of the circuit: { B: the building (grandstands.js), seed, lit: its floods light the track, clear: circles
// [x, z, r] kept free of trees }.
function venueStands(track) {
  if (track._stands) return track._stands;
  const V = track.def.venue, out = [];
  // the first circuit's main stand, on a podium behind an apron
  if (V.grandstand) out.push({ B: straightStand(frameAt(track, 0), V.grandstand.a0, V.grandstand.a1, 16, KINDS.tribune, 'Tribune principale'), seed: 5, lit: true });
  // corner stands: [position, side (0 left, 1 right), gap behind the barrier, length, rows]
  for (const [ref, ...st] of V.stands || []) { const c = cornerStand(track, track.sOf(ref), ...st); if (c) out.push(c); }
  // surveyed stands, on their footprints
  if (V.grandstands) planGrandstands(track, V.grandstands).buildings.forEach((B, i) => out.push({ B, seed: i * 17 + 3, lit: true }));
  return track._stands = out;
}

export { stadiumAt, modernVenue, insideBarrier, frameAt, shift, clearBarrier, venueStands };
