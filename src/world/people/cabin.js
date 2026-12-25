// The RB17's quick-release yoke lies face up on the passenger seat for
// the game's running start. Negative travel moves it onto the spline,
// positive travel does the driver's harness up (in every car). Zero is
// the unoccupied car with its steering wheel fitted and its belts in the
// seat. Neither action changes the race timetable.
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { sampleKeys } from './rigmath.js';

function cabinTravel(stage, t) {
  if (stage === 'drive' || stage === 'away') return 1;
  if (stage === 'enter') return Math.max(-1, -0.16 + (t - 1) * 3.65);
  if (stage === 'fire') return t < 0.18 ? -0.16 * (1 - t / 0.18) : smoothstep(0.30, 0.78, t);
  return -1;
}

// Offsets from the locked shaft in model metres, and tilt about X.
// Lift first, then come over the knees, finally slide down the column.
// The same interpolation table drives both the right glove and the
// current, previous and shadow vertex poses.
const path = [
  0,    0.406, -0.231, 0.352, -72 * DEG,
  0.16, 0.395, -0.110, 0.322, -63 * DEG,
  0.32, 0.292, -0.005, 0.226, -41 * DEG,
  0.49, 0.144,  0.040, 0.100, -16 * DEG,
  0.66, 0.028,  0.018, 0.060,  -4 * DEG,
  0.78, 0,      0.009, 0.030,   0,
  0.95, 0,      0,     0,       0,
  1,    0,      0,     0,       0,
];
const WHEEL_PATH = Array.from({ length: 33 }, (_, i) => sampleKeys(path, 4, i / 32, []));
function wheelOffset(out, travel) {
  const u = clamp(1 + travel, 0, 1) * (WHEEL_PATH.length - 1);
  const i = Math.min(u | 0, WHEEL_PATH.length - 2);
  for (let k = 0; k < 4; k++) out[k] = lerp(WHEEL_PATH[i][k], WHEEL_PATH[i + 1][k], u - i);
  return out;
}

export { cabinTravel, WHEEL_PATH, wheelOffset };
