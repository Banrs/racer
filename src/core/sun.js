// Where the sun stands for a race's time of day. Two scales share one parameter t, so a race's arc of time can run
// from t0 to t1 on either:
//   t >= -2: the compressed evening the circuit was laid out for: -1 mid-afternoon (33 deg) .. 0 golden hour (11 deg)
//            .. 1 deep blue hour (-6.5 deg) .. 2 night (-24 deg);
//   t < -2:  the clock, t = solar hours - 24 (so it still grows with time): 07:00 is -17, 12:30 is -11.5.
// The clock is the real sun of an early-July day (declination 22.5 deg) at the circuit's latitude, 46 deg N (the Alps)
// unless given; there the evening scale, the same everywhere, matches it within a degree or two (at t = -1 the clock
// gives 33 deg in the west at 16:22).
import { DEG } from './math.js';

const LAT = 46, DEC = 22.5 * DEG;     // (LAT in degrees)
const CLOCK = -2;
const isClock = (t) => t < CLOCK;
const hoursOf = (t) => t + 24;

// Unit vector toward the sun (x east, y up, z south) and its elevation (rad). lat: degrees north.
function sunAt(t, lat = LAT) {
  if (isClock(t)) {
    const phi = lat * DEG;
    const ha = (hoursOf(t) - 12) * 15 * DEG;
    const e = -Math.cos(DEC) * Math.sin(ha);
    const n = Math.sin(DEC) * Math.cos(phi) - Math.cos(DEC) * Math.cos(ha) * Math.sin(phi);
    const u = Math.sin(DEC) * Math.sin(phi) + Math.cos(DEC) * Math.cos(ha) * Math.cos(phi);
    return { dir: [e, u, -n], el: Math.asin(u) };
  }
  const el = (t < 0 ? 11 - 22 * t : 11 - 17.5 * t) * DEG;     // +33 deg (afternoon) .. +11 deg (golden hour) .. -6.5 deg .. -24 deg
  const az = (t < 0 ? 203 + 28 * t : 203 + 14 * t) * DEG;     // from west-south-west round past west to north-west; 0 = east, 90 = south
  return { dir: [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)], el };
}
const sunElevDeg = (t) => sunAt(t).el / DEG;

const TIME_OF_DAY = {
  morning:   { label: 'Morning',     arc: [-17, -16.25],   intro: -16.9, light: 'Morning sun',             kicker: 'Morning race' },
  noon:      { label: 'Midday',      arc: [-11.5, -10.75], intro: -11.4, light: 'Midday sun',              kicker: 'Midday race' },
  afternoon: { label: 'Afternoon',   arc: [-1, -0.55],     intro: -0.9,  light: 'Afternoon sun',           kicker: 'Afternoon race' },
  golden:    { label: 'Golden hour', arc: [-0.2, 0.3],     intro: -0.15, light: 'Golden hour',             kicker: 'Golden hour race' },
  dusk:      { label: 'Dusk',        arc: [0.05, 0.97],    intro: 0.12,  light: 'Golden hour → blue hour', kicker: 'Tonight’s race' },
  night:     { label: 'Night',       arc: [2.0, 2.1],      intro: 2.0,   light: 'Night, full moon',        kicker: 'Night race' },
};
const TIME_OF_DAY_IDS = Object.keys(TIME_OF_DAY);

export { sunAt, sunElevDeg, isClock, TIME_OF_DAY, TIME_OF_DAY_IDS };
