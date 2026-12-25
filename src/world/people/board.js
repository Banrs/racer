// Climbing in at a Le Mans start: the door up under the left hand, the right boot over the sill, a seat on it, the left
// boot after, down into the seat, the door shut from inside, both hands to the wheel.
//
// Each limb has a list of what it holds or stands on, and from when to when; between two holds it travels, off the one along
// its surface's normal and down onto the next. The pelvis has a few keys. The seat (seat.js) takes over limb by limb. The
// time T runs 0..1 through the climb ('enter') and 1..2 through the start ('fire'). Car MODEL frame, metres and degrees.
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { v3set, v3copy, m3copy, m3mul, m3vec, m3blend, m3euler, m3fromAxisAngle, sampleKeys, doorPoint, steerWheelInfo } from './rigmath.js';
import { cabinTravel } from './cabin.js';
import { GRASP, mixGrasp } from './hands.js';
import { poseSeated } from './seat.js';
import { Goal } from './goal.js';

// A hand's hold: the point under the palm, the way out of that surface, the thumb's direction, the elbow's, the grasp, and
// whether it moves with the door. A boot's: the ankle, its yaw and pitch, the knee's direction. A boot's row may end with
// the height and the z it swings by on its way there, over the sill.
const hold = (at, out, thumb, elbow, grasp, onDoor = false) => ({ at, out, thumb, elbow, grasp: GRASP[grasp], onDoor });
const stand = (at, yaw, pitch, knee) => ({ at, yaw, pitch, knee });
const START = 'start', SEAT = 'seat';                            // as the run left it; as the driver sits
const STEP = 0.065;                                              // the last step of the run, one boot and then the other: 0.21 s

const HANDLE = {
  lmp: hold([-0.405, 0.840, 0.012], [0, -0.90, -0.40], [0, 0.40, -0.90], [-0.15, -0.50, -0.85], 'hook', true),
  rb17: hold([-0.470, 0.845, 0.025], [0, -0.92, -0.35], [0, 0.35, -0.92], [-0.15, -0.50, -0.85], 'hook', true),
};
const ENTRY = {
  // The deck beside the driver lies 0.57 m up from the flank (x = -1.0) to the sill's lip (x = -0.45, 0.60); the opening
  // above it runs from the open door, hanging ahead of z = -0.40, back to the pillar at z = 0, and up through the roof out
  // to x = -0.08; the cushion is at x = -0.14, 0.15 m up.
  lmp: {
    sit: [0.30, 0.42], settle: [0.66, 0.82],
    // [T, pelvis x y z, its yaw pitch roll, the spine's bend twist side, gaze pitch yaw]
    body: [
      [0, -1.24, 0.930, 0.02, -90, -14, 0, -10, 0, 0, -22, -90],
      [0.07, -1.19, 0.880, 0.05, -88, -36, 0, -22, 8, 0, -26, -80],
      [0.20, -1.21, 0.945, 0.03, -62, -18, -6, -14, 8, 0, -30, -60],
      [0.31, -1.02, 0.910, 0.01, -36, -10, -6, -16, 4, 2, -36, -38],
      [0.41, -0.74, 0.780, -0.01, -20, 4, 4, -20, 0, 6, -32, -22],
      [0.51, -0.49, 0.790, -0.04, -8, 13, 8, -14, 0, 8, -30, -8],
      [0.60, -0.29, 0.650, -0.14, -2, 24, 10, -8, -2, 8, -20, -4],
      [0.68, -0.18, 0.370, -0.36, 0, 36, 9, -6, 0, 8, -12, 0],
    ],
    hands: [[
      ['handle', -1, 0.26],
      [hold([-0.93, 0.570, -0.10], [0, 1, 0], [0.7, 0, -0.7], [-0.75, -0.1, 0.65], 'flat'), 0.41, 0.555],
      [hold([-0.300, 0.700, -0.360], [-0.95, 0, -0.25], [0, 0.95, 0.3], [-0.15, -0.85, -0.5], 'hook', true), 0.82, 1.44],
      [SEAT, 1.74, 9],
    ], [
      [START, -1, 0], [hold([-0.39, 0.985, 0.050], [-0.45, 0.88, 0], [0, 0, -1], [0.2, -0.2, 0.8], 'flat'), 0.09, 0.40],
      [hold([-0.19, 1.000, -0.36], [-0.4, 0.6, 0.6], [-1, 0, 0.3], [0.8, -0.3, -0.5], 'hook'), 0.57, 0.70], [SEAT, 0.84, 9],
    ]],
    feet: [[
      [START, -1, STEP], [stand([-1.19, 0.084, -0.145], -36, 0, [-0.1, 0.3, -0.9]), 2 * STEP, 0.38],
      [stand([-0.24, 0.360, -0.62], -8, 18, [-0.2, 1, -0.35]), 0.69, 0.695, [0.95, -0.38]], [SEAT, 0.80, 9],
    ], [
      [START, -1, STEP], [stand([-1.24, 0.084, 0.100], -88, 0, [0.75, 0.2, 0.6]), 2 * STEP, 0.13],
      [stand([-0.19, 0.360, -0.56], -6, 14, [0.06, 1, -0.38]), 0.42, 0.52, [1.02, -0.10]], [SEAT, 0.70, 9],
    ]],
  },
  // The open door stands wholly ahead of z = -0.55. The deck rises from 0.54 m at the outside of the pod to 0.71 beside the
  // seat; the opening runs from there up through the roof to x = -0.10, back to the pillar at z = 0. Once seated, the right
  // hand fetches the yoke from the passenger's cushion.
  rb17: {
    sit: [0.30, 0.42], settle: [0.62, 0.78],
    body: [
      [0, -1.24, 0.930, 0.02, -90, -14, 0, -10, 0, 0, -24, -90],
      [0.07, -1.23, 0.890, 0.06, -86, -30, 0, -18, 8, 0, -16, -80],
      [0.12, -1.29, 0.925, 0.06, -76, -14, -3, -12, 8, 0, -18, -72],
      [0.20, -1.20, 0.945, 0.03, -60, -22, -6, -16, 8, 0, -30, -56],
      [0.31, -1.00, 0.940, 0.00, -34, -14, -5, -20, 4, 2, -36, -36],
      [0.41, -0.74, 0.870, -0.04, -20, 2, 5, -22, 0, 6, -32, -22],
      [0.51, -0.50, 0.880, -0.08, -9, 12, 8, -14, 0, 8, -30, -8],
      [0.60, -0.31, 0.700, -0.17, -3, 20, 12, -10, -2, 12, -20, -6],
      [0.67, -0.22, 0.430, -0.24, 0, 28, 10, -8, 0, 14, -12, -4],
    ],
    hands: [[
      ['handle', -1, 0.155],
      [hold([-0.82, 0.592, -0.060], [-0.45, 0.89, 0], [0.7, 0, -0.7], [-0.85, 0.1, 0.35], 'flat'), 0.36, 0.555],
      [hold([-0.400, 0.700, -0.620], [-0.96, -0.11, -0.1], [0.1, 0.9, 0.45], [-0.5, -0.8, 0.3], 'hook', true), 0.82, 1.44],
      [SEAT, 1.74, 9],
    ], [
      [START, -1, 0], [hold([-0.42, 0.862, 0.080], [-0.55, 0.82, 0.1], [0, 0, -1], [0.3, -0.1, 0.8], 'flat'), 0.09, 0.40],
      [hold([-0.18, 0.970, -0.47], [-0.4, 0.6, 0.6], [-1, 0, 0.3], [0.8, -0.3, -0.5], 'hook'), 0.58, 0.64], [SEAT, 0.77, 9],
    ]],
    feet: [[
      [START, -1, STEP], [stand([-1.16, 0.084, -0.180], -36, 0, [-0.1, 0.3, -0.9]), 2 * STEP, 0.38],
      [stand([-0.25, 0.350, -0.60], -5, 17, [-0.2, 1, -0.35]), 0.69, 0.695, [1.05, -0.46]], [SEAT, 0.80, 9],
    ], [
      [START, -1, STEP], [stand([-1.24, 0.084, 0.100], -88, 0, [0.75, 0.2, 0.6]), 2 * STEP, 0.13],
      [stand([-0.15, 0.335, -0.62], -3, 18, [0.2, 1, -0.3]), 0.43, 0.52, [1.06, -0.10]], [SEAT, 0.70, 9],
    ]],
  },
};
for (const e of Object.values(ENTRY)) e.keys = Float64Array.from(e.body.flat());
const entryOf = (model) => (model.driverRig ? 'rb17' : 'lmp');

const start = new Goal(), seat = new Goal(), climb = new Goal(), next = new Goal(), out = [0, 1].map(() => new Float64Array(3));
const V = Array.from({ length: 3 }, () => new Float64Array(3)), R = new Float64Array(9), H = new Float64Array(9), K = new Float64Array(11);

// Hand i of `G` on hold h, seen in a frame turned by `turn` and moved by `shift` from the car's; and the way out of there.
function take(rig, G, i, h, wheel, open, away, turn = null, shift = null) {
  const g = G.hand[i], [at, normal, thumb] = V;
  v3copy(at, h.at); v3set(normal, -h.out[0], -h.out[1], -h.out[2]); v3copy(thumb, h.thumb); v3copy(g.elbow, h.elbow);
  if (h.onDoor) {                                                // the hand slips round it as the door turns, to spare the wrist
    doorPoint(wheel, h.at, open, at); m3fromAxisAngle(R, ...wheel.doorAxis, -0.25 * wheel.doorAngle * open);
    m3vec(normal, R, normal); m3vec(thumb, R, thumb);
  }
  if (turn) { for (const v of [at, normal, thumb, g.elbow]) m3vec(v, turn, v); for (let k = 0; k < 3; k++) at[k] += shift[k]; }
  rig.hold(G, i, at, normal, thumb);
  for (let k = 0; k < 3; k++) away[k] = -normal[k];
  g.grasp.set(h.grasp); v3set(g.own, 1, 0, 0.5);
}
// The runner's left hand on the door's handle.
const reachDoor = (rig, G, car, open, turn, shift) => take(rig, G, 0, HANDLE[entryOf(car.model)], steerWheelInfo(car.model), open, out[0], turn, shift);

// The hold a limb is on or leaves, the one it is on its way to, and how far it has got (starting and landing at rest).
function between(list, T) {
  let k = list.length - 1;
  while (k > 0 && T < list[k][1]) k--;
  const from = list[k], to = list[k + 1], s = to ? clamp((T - from[2]) / (to[1] - from[2]), 0, 1) : 0;
  return [from, to, s * s * s * (10 + s * (6 * s - 15))];
}
// From a to b, setting off along `u` and arriving against `w`.
const arc = (o, a, u, b, w, s) => { const q = 1 - s, c1 = 3 * q * q * s, c2 = 3 * q * s * s, c0 = q * q * q + c1, c3 = s * s * s + c2; for (let k = 0; k < 3; k++) o[k] = c0 * a[k] + c1 * u[k] + c2 * w[k] + c3 * b[k]; };

function hand(rig, G, i, list, T, wheel, handle, open) {
  const [from, to, s] = between(list, T), on = (X, [what], away) => {
    if (what === START || what === SEAT) { X.arm(what === START ? start : seat, i, 1); v3set(away, 0, what === SEAT ? 0.9 : 0, 0); }
    else take(rig, X, i, what === 'handle' ? handle : what, wheel, open, away);
  };
  on(G, from, out[0]);
  if (!(s > 0)) return;
  on(next, to, out[1]);
  const a = G.hand[i], b = next.hand[i], lift = clamp(0.45 * Math.hypot(a.at[0] - b.at[0], a.at[1] - b.at[1], a.at[2] - b.at[2]), 0.02, 0.16), mid = 4 * s * (1 - s);
  for (const v of out) for (let k = 0; k < 3; k++) v[k] *= lift;
  arc(a.at, a.at, out[0], b.at, out[1], s); m3blend(a.turn, a.turn, b.turn, s);
  for (let k = 0; k < 3; k++) a.elbow[k] = lerp(a.elbow[k], b.elbow[k], s);
  mixGrasp(a.grasp, a.grasp, b.grasp, s); mixGrasp(a.grasp, a.grasp, GRASP.open, 0.6 * mid);
  for (let k = 0; k < 3; k++) a.own[k] = lerp(a.own[k], b.own[k], s) * (k ? 1 : 1 - mid);
}

function boot(G, i, list, T, ls) {
  // the boot still in the air comes down first, or else the right one
  const first = start.foot[0].pull < start.foot[1].pull ? 0 : 1, at = i === first && T < 2 * STEP ? Math.min(2 * STEP, T + STEP) : T;
  const [from, to, s] = between(list, at), on = (X, [what]) => {
    if (what === START || what === SEAT) { X.leg(what === START ? start : seat, i, 1); return; }
    const f = X.foot[i], [x, y, z] = what.at;
    v3set(f.at, x, y < 0.1 ? y * ls : y, z); m3euler(f.turn, what.pitch * DEG, what.yaw * DEG, 0); v3copy(f.knee, what.knee); v3set(f.own, 1, 0, 0);
  };
  on(G, from);
  if (!(s > 0)) return;
  on(next, to);
  const a = G.foot[i], b = next.foot[i], mid = 4 * s * (1 - s), [u, w] = out;
  const [high, back] = to[3] ?? [Math.max(a.at[1], b.at[1]) + (to[0] === SEAT ? 0 : 0.09), b.at[2]];
  v3set(u, 0, high - a.at[1], 0); v3set(w, 0, high - b.at[1], back - b.at[2]);
  arc(a.at, a.at, u, b.at, w, s); m3blend(a.turn, a.turn, b.turn, s);
  if (to[0] !== SEAT) { const dip = -0.55 * mid * (1 - s); m3mul(H, a.turn, m3euler(R, dip, 0, 0)); m3copy(a.turn, H); }      // (the toes hang as the leg picks up)
  for (let k = 0; k < 3; k++) a.knee[k] = lerp(a.knee[k], b.knee[k], s) + (k === 1 && T > 2 * STEP ? mid : 0);      // (over the sill the knee comes up first)
  a.own[0] = lerp(a.own[0], b.own[0], s) * (1 - mid); a.own[1] = lerp(a.own[1], b.own[1], s);
}

// The goal at t of 'enter' or 'fire'; returns how far the driver has settled into the seat.
function poseBoarding(rig, G, { profile, mode, t = 0, time, car, doorOpen = 0 }, trail) {
  const T = clamp(t, 0, 1) + (mode === 'fire' ? 1 : 0), name = entryOf(car.model), E = ENTRY[name], wheel = steerWheelInfo(car.model), ls = profile.legScale, during = ([a, b]) => smoothstep(a, b, T);
  const press = poseSeated(rig, seat, profile, car, car.model.driverRig ? Math.min(0, cabinTravel(mode, clamp(t, 0, 1))) : 0), sat = during(E.settle);
  G.copy(seat);
  if (sat < 1) {
    const [x, y, z, yaw, pitch, roll, bend, twist, side, gazePitch, gazeYaw] = sampleKeys(E.keys, 11, T, K);
    v3set(climb.hips, x, y + 0.93 * (ls - 1) * (1 - during(E.sit)), z);      // (the legs' length raises the standing pelvis, not the one on the sill)
    m3euler(climb.hipsTurn, pitch * DEG, yaw * DEG, roll * DEG); m3euler(climb.head, gazePitch * DEG, gazeYaw * DEG, (roll + side) * 0.3 * DEG);
    climb.bend[0] = climb.bend[1] = 0.5 * bend * DEG; climb.bend[2] = twist * DEG; climb.bend[3] = side * DEG;
    const came = trail?.coast(start, time);
    if (!came) { start.copy(climb); for (const i of [0, 1]) { hand(rig, start, i, E.hands[i].slice(1), 0, wheel, HANDLE[name], doorOpen); boot(start, i, E.feet[i].slice(1), 0, ls); } }
    G.trunk(start, 1); G.trunk(climb, came ? smoothstep(0, 0.09, T) : 1); G.trunk(seat, sat);
  }
  rig.fit(profile, lerp(1, press, sat));
  for (const i of [0, 1]) { hand(rig, G, i, E.hands[i], T, wheel, HANDLE[name], doorOpen); boot(G, i, E.feet[i], T, ls); }
  return sat;
}

export { poseBoarding, reachDoor };
