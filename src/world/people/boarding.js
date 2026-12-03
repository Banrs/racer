// Le Mans start boarding, shared by the race (src/sim/race.js: the timetable, the door, the runner's stride) and the
// driver rig (rig.js: the animation), so the door, the hand on it and the feet on the road stay in step everywhere.
// Car MODEL frame: +X right, +Y up, -Z forward; the driver's door is on the left (-X).
import { clamp, smoothstep } from '../../core/math.js';

// Where the driver pulls up at the door: the pelvis over this point, facing the car (+X), boots clear of the sidepod
// (its flank is at x = -1.00).
const ARRIVAL = { x: -1.24, z: 0.02 };

// The door through the boarding (stage t, 0..1):
//   enter: the driver's hand takes the rear edge and pulls it up and out (DOOR_PULL[0] -> [1], to DOOR_HANDED open),
//          then the gas strut lifts it the rest of the way (by DOOR_PULL[2]);
//   fire:  pulled down from the inside handle (DOOR_SHUT[0] -> [1]) and latched.
const DOOR_PULL = [0.07, 0.19, 0.25];
const DOOR_HANDED = 0.85;
const DOOR_SHUT = [0.06, 0.48];

function doorOpenAt(stage, t) {
  if (stage === 'enter') {
    if (t <= DOOR_PULL[1]) return DOOR_HANDED * smoothstep(DOOR_PULL[0], DOOR_PULL[1], t);
    return DOOR_HANDED + (1 - DOOR_HANDED) * smoothstep(DOOR_PULL[1], DOOR_PULL[2], t);
  }
  if (stage === 'fire') return 1 - smoothstep(DOOR_SHUT[0], DOOR_SHUT[1], t);
  return 0;
}

// One full running stride (left + right step, m) at speed v (m/s): short quick steps when jogging, long ones flat out
// (~2.1 m at 3 m/s, ~3.3 m at 7 m/s). The race advances each runner's gait phase by distance / strideLength, and the rig
// lays the stance foot down with exactly that travel, so the planted boot never slides.
const strideLength = (v) => clamp(1.15 + 0.31 * v, 1.2, 3.4);

export { ARRIVAL, DOOR_PULL, DOOR_HANDED, DOOR_SHUT, doorOpenAt, strideLength };
