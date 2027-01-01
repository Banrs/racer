// Camera places round a car, for the film out of the garage (driveout.js) and the race that follows it (openingshot.js).
// A place is told from the car: turn (0 ahead of its nose, a half turn behind it), distance and height, and how the camera
// is aimed: yaw off the car, pitch, lens. Going from one to another it circles the car, and never passes through it.
import { DEG, clamp, wrapAngle } from '../core/math.js';

// Where the film hands the car over to the race, in the car's own axes (right, up, aft; m). The film ends at rest in this
// place and the race's first picture is taken from it, so the car stands on the same pixels either side of the cut.
const HANDOVER = { eye: [0.95, 0.66, 7.6], at: [0, 0.74, -1.5], fov: 36 * DEG };

// (an upright screen sees as much to the sides as it needs of the car)
const widen = (fov, aspect) => 2 * Math.atan(Math.tan(fov / 2) * Math.max(1, 1.45 / aspect));

// eye, and f the way it looks (unit), both from the car's place with its nose toward -z
function placeOf(eye, f, fov) {
  const away = Math.atan2(-eye[0], -eye[2]);                  // (the heading from the camera to the car)
  return { turn: Math.atan2(eye[0], -eye[2]), dist: Math.hypot(eye[0], eye[2]), y: eye[1], yaw: wrapAngle(Math.atan2(f[0], f[2]) - away), pitch: Math.asin(clamp(f[1], -1, 1)), fov };
}
function lookAt(eye, at, fov) {
  const f = at.map((v, k) => v - eye[k]), l = Math.hypot(...f);
  return placeOf(eye, f.map((v) => v / l), fov);
}
// Minimum-jerk blend with both velocity and acceleration zero at each stop.
function easeShot(time, duration) {
  const t = clamp(time / duration, 0, 1);
  return t * t * t * (10 + t * (6 * t - 15));
}
// Keep the choice of orbit fixed as a target moves through the opposite heading.
function between(a, b, k, reference = b.turn) {
  const out = {};
  for (const key of ['dist', 'y', 'pitch', 'fov']) out[key] = a[key] + (b[key] - a[key]) * k;
  out.turn = a.turn + (wrapAngle(reference - a.turn) + b.turn - reference) * k;
  out.yaw = a.yaw + wrapAngle(b.yaw - a.yaw) * k;
  return out;
}
// The camera there: where it stands, and the way it looks
function viewFrom(p) {
  const eye = [Math.sin(p.turn) * p.dist, p.y, -Math.cos(p.turn) * p.dist], h = Math.atan2(-eye[0], -eye[2]) + p.yaw, c = Math.cos(p.pitch);
  return { eye, f: [Math.sin(h) * c, Math.sin(p.pitch), Math.cos(h) * c], fov: p.fov };
}

export { HANDOVER, widen, easeShot, placeOf, lookAt, between, viewFrom };
