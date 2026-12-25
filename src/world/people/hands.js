// What the fingers do. A grasp is, for thumb, index, middle, ring and little finger, the bend of the knuckle, the middle
// and the end joint from straight, and the spread (the thumb's: its turn across the palm), in degrees.
import { lerp } from '../../core/math.js';

const REST_CURL = [[14, 18, 12], [26, 36, 22]];                 // how the mesh rests: the thumb, a finger
const grasp = (...fingers) => Float64Array.from(fingers.flat());
const GRASP = {
  // hanging, or a runner's: half closed, each finger a little more than the one before
  easy: grasp([12, 16, 14, 8], [22, 32, 18, 3], [28, 38, 22, 0], [34, 42, 24, -2], [36, 40, 22, -6]),
  run: grasp([18, 30, 24, 22], [46, 62, 30, 0], [54, 66, 34, 0], [58, 66, 34, 0], [58, 62, 32, -2]),
  // round a wheel's grip, the thumb along its face: closed on the meshes of the cars' wheels until each joint met them
  rim: grasp([22, 8, 10, 26], [36, 12, 56, 2], [47, 20, 54, 0], [50, 15, 54, 0], [43, 12, 36, -2]),
  // hooked in a handle or over an edge
  hook: grasp([10, 20, 16, 14], [38, 72, 40, 0], [42, 76, 42, 0], [44, 76, 42, 0], [46, 70, 40, -2]),
  // the weight on a flat hand
  flat: grasp([-4, 10, 6, -14], [-6, 10, 4, 7], [-8, 10, 4, 1], [-6, 10, 4, -5], [-4, 12, 6, -12]),
  open: grasp([-6, 6, 4, -8], [4, 14, 8, 6], [4, 16, 8, 0], [6, 18, 10, -4], [8, 18, 10, -10]),
};
// Into `out`: b's share w of the way from a.
const mixGrasp = (out, a, b, w) => { for (let k = 0; k < 20; k++) out[k] = lerp(a[k], b[k], w); return out; };

export { REST_CURL, GRASP, mixGrasp };
