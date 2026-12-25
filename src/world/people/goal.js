// What a body is asked to do, in the frame it stands in: the pelvis, the bend of the spine over it, the head's direction,
// and for each hand and foot where it is, how it is turned and how hard it holds on. A whole-body pose is a couple of
// hundred numbers here, and the change from one to another is a blend of them; rig.js makes the body from them.
import { lerp } from '../../core/math.js';
import { m3copy, m3blend, m3mul, m3Tmul, m3vec, m3fromAxisAngle } from './rigmath.js';

const HAND = 29, FOOT = 8, SIZE = 7 + 2 * HAND + 2 * FOOT;      // (numbers that blend straight; the rest are rotations)
class Goal {
  constructor() {
    const v = this.v = new Float64Array(SIZE), at = (o, n) => v.subarray(o, o + n), m3 = () => new Float64Array(9);
    this.hips = at(0, 3); this.bend = at(3, 4);                 // m; radians: low back, high back, turn, lean
    this.hipsTurn = m3(); this.head = m3();
    // hand: the wrist's place, the elbow's direction, [pull: 1 holds on, 0 hangs in the air; loose: 1 rides with the
    // forearm; room: how far from the spine the car's sides let the elbow out, m], the fingers (hands.js).
    // foot: the ankle's place, the knee's direction, [pull, the bend at the ball].
    this.hand = [0, 1].map((i) => { const o = 7 + i * HAND, own = at(o + 6, 3); return { at: at(o, 3), elbow: at(o + 3, 3), own, grasp: at(o + 9, 20), turn: m3(), get pull() { return own[0]; }, get loose() { return own[1]; }, get room() { return own[2]; } }; });
    this.foot = [0, 1].map((i) => { const o = 7 + 2 * HAND + i * FOOT, own = at(o + 6, 2); return { at: at(o, 3), knee: at(o + 3, 3), own, turn: m3(), get pull() { return own[0]; }, get ball() { return own[1]; } }; });
    this.turns = [this.hipsTurn, this.head, this.hand[0].turn, this.hand[1].turn, this.foot[0].turn, this.foot[1].turn];
  }
  copy(G) { this.v.set(G.v); G.turns.forEach((m, k) => m3copy(this.turns[k], m)); return this; }
  // A share `w` of the way to G: the trunk's part, a hand's, a foot's, or all.
  trunk(G, w) { this._mix(G, w, 0, 7, 0); m3blend(this.head, this.head, G.head, w); }
  arm(G, i, w) { this._mix(G, w, 7 + i * HAND, HAND, 2 + i); }
  leg(G, i, w) { this._mix(G, w, 7 + 2 * HAND + i * FOOT, FOOT, 4 + i); }
  blend(G, w) { this.trunk(G, w); for (const i of [0, 1]) { this.arm(G, i, w); this.leg(G, i, w); } }
  _mix(G, w, from, n, turn) { for (let k = from; k < from + n; k++) this.v[k] = lerp(this.v[k], G.v[k], w); m3blend(this.turns[turn], this.turns[turn], G.turns[turn], w); }
}

// The last two goals of a runner in the frame of the car, so that the climb starts from the stride the last one left and
// how it was moving.
const COAST = 0.05;                                              // (s) how long that motion carries on
class Trail {
  constructor() { this.now = new Goal(); this.before = new Goal(); this.time = -9; this.step = 0; }
  keep(G, at, turn, carAt, carTurn, time) {
    this.step = time - this.time;
    if (this.step > 0) [this.now, this.before] = [this.before, this.now];
    this.time = time;
    const N = this.now.copy(G), R = m3Tmul(M, carTurn, turn), o = m3vec(T, transpose(carTurn), [0, 1, 2].map((k) => at[k] - carAt[k]));
    for (const p of [N.hips, N.hand[0].at, N.hand[1].at, N.foot[0].at, N.foot[1].at]) { m3vec(p, R, p); for (let k = 0; k < 3; k++) p[k] += o[k]; }
    for (const p of [N.hand[0].elbow, N.hand[1].elbow, N.foot[0].knee, N.foot[1].knee]) m3vec(p, R, p);
    for (const m of N.turns) m3copy(m, m3mul(Q, R, m));
  }
  // Into G: where that motion has got to at `time`; false when it is too long ago.
  coast(G, time) {
    const gone = time - this.time, N = this.now, B = this.before;
    if (!(gone >= 0 && gone < 0.5)) return false;
    G.copy(N);
    if (!(this.step > 1e-4 && this.step < 0.1)) return true;
    const k = COAST * (1 - Math.exp(-gone / COAST)) / this.step;
    for (let i = 0; i < SIZE; i++) G.v[i] += (N.v[i] - B.v[i]) * k;
    N.turns.forEach((m, i) => {                                  // (the last frame's turn, carried on by k)
      const D = m3mul(Q, m, transpose(B.turns[i])), a = Math.acos(Math.max(-1, Math.min(1, (D[0] + D[4] + D[8] - 1) / 2)));
      if (a > 1e-6 && a < 1) m3mul(G.turns[i], m3fromAxisAngle(M, D[7] - D[5], D[2] - D[6], D[3] - D[1], a * k), m);
    });
    return true;
  }
}
const M = new Float64Array(9), Q = new Float64Array(9), T = new Float64Array(3), X = new Float64Array(9);
const transpose = (m) => { X[0] = m[0]; X[1] = m[3]; X[2] = m[6]; X[3] = m[1]; X[4] = m[4]; X[5] = m[7]; X[6] = m[2]; X[7] = m[5]; X[8] = m[8]; return X; };

export { Goal, Trail };
