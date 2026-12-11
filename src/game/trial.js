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

// The time (s) a lap takes at the speeds of a plan (a RacingLine profile: m/s per station).
function planLapTime(line, v) {
  let t = 0;
  for (let i = 0, M = v.length; i < M; i++) t += line.dl[i] / (0.5 * (v[i] + v[(i + 1) % M]));
  return t;
}

// The medal times (s) for a car (sim Car: its racing line and parameters), slowest first.
function medalTimes(car) {
  return MEDAL_PACE.map(([difficulty, k]) => {
    const lim = aiLimits(1, difficulty);
    return k * planLapTime(car.line, car.line.makeProfile({ grip: lim.grip * (car.p.aiLimit.grip ?? 1), brake: lim.brake }));
  });
}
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

export { MEDAL_PACE, medalTimes, medalFor, loadTrace, saveTrace };
