// Time trial: one car, a flying lap, and something to beat. The medals are the rivals' own pace: the lap an AI
// driver of each difficulty turns alone in the same car (Bronze: Rookie, Silver: Pro, Gold: Ace, Alpenglow: Legend),
// worked out from the speed plan it would drive to. The player's best lap for a circuit and car is kept between
// sessions with its trace (the lap time at every mark along the lap), so the HUD's delta runs from the first lap.
import { loadJSON, saveJSON } from '../core/store.js';
import { aiLimits } from '../sim/race.js';

// [AI difficulty, the lap it drives over the lap its plan adds up to]: a plan holds the limit everywhere, a driver
// gives a little away into and out of every corner, more the nearer the limit the plan runs (measured over flying
// laps at Val d'Arvenne and Spa in both classes, within a per cent)
const MEDAL_PACE = [[0.45, 1.060], [0.62, 1.087], [0.78, 1.103], [0.92, 1.117]];
const TRACE_KEY = 'alpenglow.trace.';

// the same, by the share of the grip the plan runs at (what sets how near the limit it is) in place of the difficulty
const PACE_BY_GRIP = MEDAL_PACE.map(([difficulty, k]) => [aiLimits(1, difficulty).grip, k]);
function drivenOver(grip) {
  const P = PACE_BY_GRIP;
  let i = 1;
  while (i < P.length - 1 && grip > P[i][0]) i++;
  const f = Math.min(1, Math.max(0, (grip - P[i - 1][0]) / (P[i][0] - P[i - 1][0])));
  return P[i - 1][1] + (P[i][1] - P[i - 1][1]) * f;
}

// The lap (s) a rival of this skill (0..1: sim/race.js) in a field of this difficulty turns alone in a car (sim Car:
// its racing line and parameters).
function soloLap(car, skill, difficulty) {
  const lim = aiLimits(skill, difficulty);
  return drivenOver(lim.grip) * car.line.lapTime(car.line.makeProfile({ grip: lim.grip * (car.p.aiLimit.grip ?? 1), brake: lim.brake }));
}
// The medal times (s) for a car, slowest first: the best driver's lap at each difficulty.
const medalTimes = (car) => MEDAL_PACE.map(([difficulty]) => soloLap(car, 1, difficulty));
// The best medal a lap earns: its index into the times, -1 for none.
function medalFor(lap, times) {
  let m = -1;
  if (lap > 0) for (let i = 0; i < times.length; i++) if (lap <= times[i]) m = i;
  return m;
}

// The stored best lap for a circuit and car: { lap (s), marks (the lap time at each mark along the lap) }, or null.
// (The game takes it only if the circuit still has as many marks: game.js start.)
function loadTrace(circuit, car) {
  const t = loadJSON(TRACE_KEY + circuit + '.' + car);
  return t && t.lap > 0 && Array.isArray(t.marks) ? { lap: t.lap, marks: Float32Array.from(t.marks, (x) => +x || 0) } : null;
}
const saveTrace = (circuit, car, lap, marks) => saveJSON(TRACE_KEY + circuit + '.' + car, { lap, marks: Array.from(marks, (x) => Math.round(x * 1000) / 1000) });

export { MEDAL_PACE, soloLap, medalTimes, medalFor, loadTrace, saveTrace };
