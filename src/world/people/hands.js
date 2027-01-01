// What the fingers do. A grasp is, for thumb, index, middle, ring and little finger, the bend of the knuckle, the middle
// and the end joint from straight, and the spread (the thumb's: its turn across the palm), in degrees.
import { DEG, lerp } from '../../core/math.js';

const REST_CURL = [[14, 18, 12], [26, 36, 22]];                 // how the mesh rests: the thumb, a finger
const grasp = (...fingers) => Float64Array.from(fingers.flat());
const GRASP = {
  // hanging, or a runner's: half closed, each finger a little more than the one before
  easy: grasp([12, 16, 14, 8], [22, 32, 18, 3], [28, 38, 22, 0], [34, 42, 24, -2], [36, 40, 22, -6]),
  run: grasp([18, 30, 24, 22], [46, 62, 30, 0], [54, 66, 34, 0], [58, 66, 34, 0], [58, 62, 32, -2]),
  // supporting an inverted or detached wheel with the thumb along its face
  rim: grasp([22, 8, 10, 26], [36, 12, 56, 2], [47, 20, 54, 0], [50, 15, 54, 0], [43, 12, 36, -2]),
  // hooked in a handle or over an edge
  hook: grasp([10, 20, 16, 14], [38, 72, 40, 0], [42, 76, 42, 0], [44, 76, 42, 0], [46, 70, 40, -2]),
  // the weight on a flat hand
  flat: grasp([-4, 10, 6, -14], [-6, 10, 4, 7], [-8, 10, 4, 1], [-6, 10, 4, -5], [-4, 12, 6, -12]),
  open: grasp([-6, 6, 4, -8], [4, 14, 8, 6], [4, 16, 8, 0], [6, 18, 10, -4], [8, 18, 10, -10]),
};
// Palm reference in mm (out, up, aft in the wheel frame), roll, tilt, rake, then the five fingers.
// The gloved thumbs enter the upper slots, or the dished thumb rests on the RB17.
// Calibrated against the handles, spokes and shifters of each wheel.
function hold(x, y, z, roll, tilt, rake, ...digits) {
  roll *= DEG; rake *= DEG;
  return { x: x / 1000, y: y / 1000, z: z / 1000, roll, tilt: tilt * DEG, rake, digits,
    cr: Math.cos(rake), sr: Math.sin(rake), cf: Math.cos(roll), sf: Math.sin(roll) };
}
const WHEEL_HOLD = {
  ferrari_sf26: hold(136, -49.9, -8.5, 36.8, 28.1, -8.6,
    7, 45, 24, 17,  47, 27, 33, 3,  51, 45, 26, 1,  58, 35, 32, -1,  54, 23, 28, -3),
  ferrari_499p: hold(145.1, -13.7, 31.2, 32.7, 23.6, -8.3,
    11, 25, 43, 5,  44, 21, 34, 4,  46, 37, 29, 0,  53, 27, 30, -1,  50, 20, 29, -3),
  ferrari_296gt3: hold(146.5, -19.5, 9.2, 33.2, 17.4, -19.6,
    9, 20, 37, 6,  48, 19, 30, 3,  47, 47, 25, 1,  52, 37, 26, -1,  42, 20, 31, -3),
  redbull_rb17: hold(155.6, -21.6, 2.6, 7, 13.6, -2.9,
    5, 10, 30, -2,  44, 26, 28, 3,  44, 39, 33, -1,  46, 42, 28, -1,  39, 20, 29, -3),
  alpenglow_arete_gt3: hold(153.8, -31.1, 6.9, 34.4, 25.8, -13.9,
    5, 26, 45, 3,  48, 18, 31, 3,  49, 46, 23, 2,  58, 34, 28, -1,  47, 32, 30, -3),
};

// Into `out`: b's share w of the way from a.
const mixGrasp = (out, a, b, w) => { for (let k = 0; k < 20; k++) out[k] = lerp(a[k], b[k], w); return out; };

export { REST_CURL, GRASP, WHEEL_HOLD, mixGrasp };
