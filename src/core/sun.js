// Where the sun stands for a race's time of day. Two scales share one parameter t, so a race's arc of time can run
// from t0 to t1 on either:
//   t >= -2: the compressed evening the circuit was laid out for: -1 mid-afternoon (33 deg) .. 0 golden hour (11 deg)
//            .. 1 deep blue hour (-6.5 deg) .. 2 night (-24 deg);
//   t < -2:  the clock, t = solar hours - 24 (so it still grows with time): 07:00 is -17, 12:30 is -11.5.
// The clock is the real sun of an early-July day at 46 deg N (the Alps: declination 22.5 deg); the evening scale
// matches it within a degree or two (at t = -1 the clock gives 33 deg in the west at 16:22).
import { DEG } from './math.js';

const LAT = 46 * DEG, DEC = 22.5 * DEG;
const CLOCK = -2;
const isClock = (t) => t < CLOCK;
const hoursOf = (t) => t + 24;

// Unit vector toward the sun (x east, y up, z south) and its elevation (rad).
function sunAt(t) {
  if (isClock(t)) {
    const ha = (hoursOf(t) - 12) * 15 * DEG;
    const e = -Math.cos(DEC) * Math.sin(ha);
    const n = Math.sin(DEC) * Math.cos(LAT) - Math.cos(DEC) * Math.cos(ha) * Math.sin(LAT);
    const u = Math.sin(DEC) * Math.sin(LAT) + Math.cos(DEC) * Math.cos(ha) * Math.cos(LAT);
    return { dir: [e, u, -n], el: Math.asin(u) };
  }
  const el = (t < 0 ? 11 - 22 * t : 11 - 17.5 * t) * DEG;     // +33 deg (afternoon) .. +11 deg (golden hour) .. -6.5 deg .. -24 deg
  const az = (t < 0 ? 203 + 28 * t : 203 + 14 * t) * DEG;     // from west-south-west round past west to north-west; 0 = east, 90 = south
  return { dir: [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)], el };
}
const sunElevDeg = (t) => sunAt(t).el / DEG;

export { sunAt, sunElevDeg, isClock, hoursOf };
