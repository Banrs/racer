// The imported body hangs on 22 of MakeHuman's bones brought together. This spreads its weights over the game's joints
// (world/people/skeleton.js): the trunk's over five vertebrae and the neck's over two by height, a limb's along its twist
// joints, and the glove's over the hand by the nearest digit.
import { BONE, BONE_COUNT, DIGITS } from '../../src/world/people/skeleton.js';
import { DRIVER_BODY } from '../../src/world/people/driverbody.js';

const GROUPS = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', ...['clavicle', 'upperArm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'toe'].flatMap((n) => [n + 'L', n + 'R'])];
const GLOVE = 1, { min, max, hypot } = Math, bones = DRIVER_BODY.bones, at = (name) => bones[BONE[name]].head, tip = (name) => bones[BONE[name]].tail;
const ease = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const along = (p, a, b) => { const d = b.map((x, k) => x - a[k]); return ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2); };
// where a point lies along a and b (0..1, on beyond them), and how far from that stretch
const beside = (p, a, b) => { const t = along(p, a, b), k = min(1, max(0, t)); return { t, away: hypot(...p.map((x, i) => x - a[i] - (b[i] - a[i]) * k)) }; };
// weight `w` shared out between the two of `stops` ([joint, place]) that `x` lies between
function share(put, stops, x, w) {
  let i = 0; while (i < stops.length - 2 && x > stops[i + 1][1]) i++;
  const [a, from] = stops[i], [b, to] = stops[i + 1], k = min(1, max(0, (x - from) / (to - from)));
  put(a, w * (1 - k)); put(b, w * k);
}
const TRUNK = [['hips', 0.985], ['spine1', 1.076], ['spine2', 1.135], ['spine3', 1.232], ['spine4', 1.360], ['spine5', 1.470]], NECK = [['neck1', 1.545], ['neck2', 1.60]];
// the limb's twist joints from its near end to its far one; each limb's cloth turns over the middle of its length
const TWIST = { upperArm: [['armRoll', 0.08], ['armMid', 0.5], ['upperArm', 0.92]], forearm: [['forearm', 0.10], ['foreMid', 0.5], ['foreWrist', 0.92]], thigh: [['thighRoll', 0.08], ['thighMid', 0.5], ['thigh', 0.92]], shin: [['shin', 0.45], ['shinLow', 0.95]] };
const NEXT = { upperArm: 'forearm', forearm: 'hand', thigh: 'shin', shin: 'foot' };

const chains = Object.fromEntries(['L', 'R'].map((s) => [s, DIGITS.map((d) => ({ d, points: [...(d === 'ring' || d === 'pinky' ? [at(d + 0 + s)] : d === 'thumb' ? [] : [at('hand' + s)]), at(d + 1 + s), at(d + 2 + s), at(d + 3 + s), tip(d + 3 + s)] }))]));
function digits(put, p, s, w) {
  let best = null;
  for (const { d, points } of chains[s]) for (let k = 0; k + 1 < points.length; k++) {
    const q = beside(p, points[k], points[k + 1]), near = { ...q, d, k, thumb: d === 'thumb', length: hypot(...points[k + 1].map((x, i) => x - points[k][i])) };
    if (!best || near.away < best.away - 1e-9) best = near;
  }
  const { d, k, t, thumb, length, away } = best, joint = k + (thumb ? 1 : 0), name = (j) => (j < 0 || (j === 0 && !(d === 'ring' || d === 'pinky')) ? 'hand' : d + j) + s;
  const half = 0.0075 / length;            // a knuckle bends over 15 mm
  if (joint === 0) {                       // the palm: its two movable bones, then the knuckle
    const cup = d === 'ring' || d === 'pinky' ? ease(0.15, 0.9, t) * ease(0.030, 0.014, away) : 0, knuckle = 0.5 * ease(1 - 2 * half, 1, t);
    put('hand' + s, w * (1 - knuckle) * (1 - cup)); put(name(0), w * (1 - knuckle) * cup); put(d + 1 + s, w * knuckle);
  } else if (thumb && joint === 1) {       // the ball of the thumb gives way to the palm
    const own = ease(-0.1, 0.55, t) * ease(0.034, 0.012, away), end = 0.5 * ease(1 - 2 * half, 1, t);
    put('hand' + s, w * (1 - own)); put('thumb1' + s, w * own * (1 - end)); put('thumb2' + s, w * own * end);
  } else {
    const from = 0.5 * ease(2 * half, 0, t), to = joint < 3 ? 0.5 * ease(1 - 2 * half, 1, t) : 0;
    put(name(joint - 1), w * from); put(d + joint + s, w * (1 - from - to)); if (to) put(d + (joint + 1) + s, w * to);
  }
}

function reskin({ positions, zones, ...old }) {
  const joints = new Uint8Array(old.joints.length), weights = new Uint8Array(old.weights.length);
  for (let v = 0; v < zones.length; v++) {
    const sum = new Float64Array(BONE_COUNT), put = (name, w) => { sum[BONE[name]] += w; }, p = [0, 1, 2].map((k) => positions[v * 3 + k]);
    for (let k = 0; k < 4; k++) {
      const w = old.weights[v * 4 + k] / 255, group = GROUPS[old.joints[v * 4 + k]], s = group.slice(-1), limb = group.slice(0, -1);
      if (!w) continue;
      if (GROUPS.indexOf(group) < 4) share(put, TRUNK, p[1], w);
      else if (group === 'neck') share(put, NECK, p[1], w);
      else if (TWIST[limb]) share(put, TWIST[limb].map(([n, x]) => [n + s, x]), along(p, at(limb + s), at(NEXT[limb] + s)), w);
      else if (limb === 'hand' && zones[v] === GLOVE) digits(put, p, s, w);
      else put(group, w);
    }
    const best = Array.from(sum, (w, j) => [j, w]).sort((a, b) => b[1] - a[1]).slice(0, 4), scale = 255 / best.reduce((q, x) => q + x[1], 0);
    let left = 255;
    for (let k = 3; k >= 0; k--) { const [j, w] = best[k], q = k ? Math.round(w * scale) : left; joints[v * 4 + k] = q ? j : 0; weights[v * 4 + k] = q; left -= q; }
  }
  return { joints, weights };
}

// The imported gauntlets stand off the arm like bells (54 mm round their mouths): drawn in to lie on the sleeve.
function fitCuffs({ positions: P, zones }) {
  for (const s of ['L', 'R']) {
    const hand = at('hand' + s), up = at('forearm' + s).map((x, k) => x - hand[k]), l = hypot(...up), cuff = [], place = (v) => up.reduce((q, x, k) => q + x / l * (P[v * 3 + k] - hand[k]), 0);
    for (let v = 0; v < zones.length; v++) if (zones[v] === GLOVE && P[v * 3] * hand[0] > 0 && place(v) > 0.015) cuff.push(v);
    const middle = (from, to) => { const ring = cuff.filter((v) => place(v) > from && place(v) < to); return [0, 1, 2].map((k) => ring.reduce((q, v) => q + P[v * 3 + k], 0) / ring.length); };
    const a = middle(0.015, 0.035), b = middle(0.065, 1);
    for (const v of cuff) { const p = [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], t = along(p, a, b), k = 0.20 * ease(0.015, 0.075, place(v)); for (let c = 0; c < 3; c++) P[v * 3 + c] += (a[c] + (b[c] - a[c]) * t - p[c]) * k; }
  }
}

export { GROUPS, fitCuffs, reskin };
