// One set lasts the race. A fresh, warm Soft defines grip 1. Medium and
// Hard trade grip for life. Lives assume Pro pace over a standard race.
// The hardest-worked wheel wears about 25% faster. wearScale accounts for
// race length. The wet curves multiply the common weather penalty. Water
// cools the rubber and limits wear, while tread blocks overheat in the dry.
// Each wheel gains heat through slip and flex and sheds it to road and water.
// Typical lap means are 81/90/99 °C at Rookie/Pro/Legend pace, plus up to
// 8 °C on the busiest tyre. Excursions add temporary dirt to the tread.
// wheel.gripScale feeds contact forces, traction control and steering.
// The weaker axle sets car.tyres.k for the rival speed planner.
import { clamp, saturate, smoothstep } from '../core/math.js';
import { G, aeroDownforce } from './params.js';

const WET_W = [0, 0.15, 0.3, 0.55, 0.85, 1];          // water on the track (sim/weather.js) at each entry of wet[]
const SLICK = [1, 0.985, 0.9, 0.74, 0.64, 0.6];
const COMPOUNDS = {
  soft: { id: 'soft', name: 'Soft', code: 'S', grip: 1, life: 1.7, window: [75, 102], squirm: 0, wet: SLICK },
  medium: { id: 'medium', name: 'Medium', code: 'M', grip: 0.988, life: 2.6, window: [80, 106], squirm: 0, wet: SLICK },
  hard: { id: 'hard', name: 'Hard', code: 'H', grip: 0.976, life: 4, window: [86, 112], squirm: 0, wet: SLICK },
  inter: { id: 'inter', name: 'Intermediate', code: 'I', grip: 1, life: 2.3, window: [55, 92], squirm: 0.3, wet: [0.955, 0.985, 1, 1, 0.94, 0.89] },
  wet: { id: 'wet', name: 'Wet', code: 'W', grip: 1, life: 2.8, window: [45, 84], squirm: 0.5, wet: [0.915, 0.95, 0.97, 0.985, 1, 1] },
};
const COMPOUND_IDS = Object.keys(COMPOUNDS);

const START_TEMP = 64;       // deg C: a set off the grid, warm but not at its window
const TRACK = 46;            // deg C a tyre settles to at rest on a dry track
const WATER_COOL = 14;       // K taken off that by a track wet through
const HEAT_WORK = 22;        // K per unit of sliding work
const HEAT_FLEX = 50;        // K per unit of carcass load at speed
const TAU = 30;              // s: how fast a tyre moves to the temperature its running holds
const WORK_CAP = 6;          // the most work counted while a tyre grips, up to SLIDE[0] of its peak slip
const SLIDE = [1.1, 3];      // past that the cap grows with the slip, to 3 x for a locked wheel: a flat spot, not a fire
// The mean work of a car's four tyres over a race against the field's difficulty (Rookie, Pro, Legend), and their
// mean flex: measured over races at Val d'Arvenne and Spa in both classes. WORK_REF: the work a compound's life counts.
const PACE_D = [0.45, 0.62, 0.92], PACE_WORK = [0.36, 0.7, 1.1], PACE_FLEX = 0.57;
const WORK_REF = 0.7;
const AXLE = [1.4, 1.1];     // the hardest-worked tyre's work over that mean, and its partner's on the axle
const ROLL = 0.4;            // the share of wear that only rolling at racing speed costs
const FLEX_SPEED = 90;       // m/s: flex is 1 at this speed under the downforce the car makes there
const SURF_WORK = [1, 1.1, 0.15, 0.25, 1];   // by surface (track.js SURF): grass and gravel give, they do not grind
const COLD = [45, 0.10];     // K below the window over which grip falls, and by how much
const HOT = [30, 0.07];      // the same above it
const HOT_WEAR = [25, 1.5];  // K above the window over which wear rises, and by how much (x 1 + this)
const WET_HEAT = 0.45;       // the share of the heat its work and its load put into a tyre that a track wet through takes away
const WET_WEAR = 0.45;       // the share of its wear a track wet through spares a tyre: water between rubber and road
const WEAR_GRIP = 0.025;     // grip a worn tyre has lost by the end of its life, before the cliff
const CLIFF = [0.7, 0.10];   // wear at which the tread is through to the base, and the grip that goes with the rest
const DIRT = [0.05, 0.7, 6]; // grip dirt costs, s on grass or gravel to pick it all up, s of track to clean it off
const WORN_OUT = [0.8, 0.03]; // wear at the flag from which a compound is marked down when choosing, and by how much at 1
const LONG_RACE = 1.6;       // standard races a set is asked to last at most: beyond, wear slows in proportion
const FLOOR = 0.8;           // the least car.tyres.k a rival's speed plans are built for (race.js)

const lerpAt = (xs, ys, x) => {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
};

// The grip of a tyre of compound c at temperature T (deg C), wear (0 new .. 1 finished), on a track holding water
// (0..1), with dirt (0..1) on its tread: a share of what the weather leaves a fresh Soft at temperature.
const wetShare = (c, water) => lerpAt(WET_W, c.wet, water);
function tyreGrip(c, T, wear, water = 0, dirt = 0) {
  const cold = saturate((c.window[0] - T) / COLD[0]) * COLD[1], hot = saturate((T - c.window[1]) / HOT[0]) * HOT[1];
  return c.grip * (1 - cold - hot) * (1 - WEAR_GRIP * wear - CLIFF[1] * smoothstep(CLIFF[0], 1, wear)) * wetShare(c, water) * (1 - DIRT[0] * dirt);
}
// The temperature (deg C) a tyre holds doing work and carrying flex (about 0.7 and 0.57 at a Pro's pace) on that track.
function tyreHeat(c, work, flex, water = 0) {
  return TRACK - WATER_COOL * water + (HEAT_WORK * work + HEAT_FLEX * flex) * (1 + c.squirm * (1 - smoothstep(0.02, 0.2, water))) * (1 - WET_HEAT * water);
}
const hotWear = (c, T) => 1 + HOT_WEAR[1] * saturate((T - c.window[1]) / HOT_WEAR[0]);
// -1: below the compound's window, 1: above it, 0: in it.
const tyreState = (c, T) => (T < c.window[0] - 4 ? -1 : T > c.window[1] + 4 ? 1 : 0);
// How much slower a set wears in a race of raceSeconds than in the circuit's standard race (stdSeconds).
const wearScale = (raceSeconds, stdSeconds) => Math.min(1, LONG_RACE * stdSeconds / Math.max(raceSeconds, 1));

// Maximise expected grip under a single forecast. Omitting the standard
// race length gives a wear-free set, as used for instrument readings.
function pickCompound({ raceSeconds, stdSeconds = Infinity, difficulty, water: sample, noise }) {
  const scale = wearScale(raceSeconds, stdSeconds), mean = lerpAt(PACE_D, PACE_WORK, difficulty), N = 24;
  const forecast = new Float64Array(N);
  if (sample) for (let i = 0; i < N; i++) forecast[i] = sample((i + 0.5) / N * raceSeconds);
  let best = 'medium', bestScore = -1;
  for (const id of COMPOUND_IDS) {
    const c = COMPOUNDS[id], wear = [0, 0];
    let sum = 0;
    for (let i = 0; i < N; i++) {
      const water = forecast[i];
      for (let j = 0; j < 2; j++) {           // the car's weaker axle: its hardest-worked tyre and that one's partner
        const work = mean * AXLE[j], T = tyreHeat(c, work, PACE_FLEX, water);
        sum += tyreGrip(c, T, wear[j], water);
        wear[j] = Math.min(1, wear[j] + (ROLL + (1 - ROLL) * work / WORK_REF) * hotWear(c, T) * (1 - WET_WEAR * water) * scale * raceSeconds / N / (c.life * stdSeconds));
      }
    }
    // (a set that would be finished before the flag is not worth the laps it was quick for)
    const score = sum / (2 * N) - WORN_OUT[1] * smoothstep(WORN_OUT[0], 1, wear[0]) + (noise ? noise() : 0);
    if (score > bestScore) { bestScore = score; best = id; }
  }
  return best;
}

// Sensor-only sets share the load and slip heating law, leaving grip untouched.
function thermalSet(p, compound) {
  return { compound, temp: new Float32Array(4).fill(START_TEMP),
    flexRef: FLEX_SPEED * (1 + aeroDownforce(p, FLEX_SPEED) / (p.mass * G)) };
}

// Fits a car (sim/vehicle.js Car) with a set. o: { stdSeconds, raceSeconds (as pickCompound), lapSeconds (a lap at
// the car's pace), length (of the lap, m) }.
function fitTyres(car, id, o) {
  const c = COMPOUNDS[id];
  car.tyres = {
    ...thermalSet(car.p, c), wear: new Float32Array(4), dirt: new Float32Array(4), grip: new Float32Array(4), k: 1,
    lifeS: c.life * o.stdSeconds / wearScale(o.raceSeconds, o.stdSeconds), paceSpeed: o.length / o.lapSeconds,
  };
  for (const w of car.wheels) w.gripBase ??= w.gripScale;
  updateTyres(car, 0, 0);
}

// One step (dt s) of a car's set on a track holding water (0..1): each tyre's temperature, wear and dirt, then its
// grip into wheel.gripScale and the car's into car.tyres.k.
function updateTyres(car, dt, water, ty = car.tyres) {
  const c = ty.compound, wheels = car.wheels;
  const move = 1 - Math.exp(-dt * (1 + water) / TAU), speed = Math.abs(car.forwardSpeed) || 0, wetK = ty.wear ? (1 - WET_WEAR * water) * dt / ty.lifeS : 0;
  for (let i = 0; i < 4; i++) {
    const w = wheels[i], on = w.onGround, loose = w.surface === 2 || w.surface === 3;
    if (dt > 0) {
      const v = Math.abs(w.vl), loadK = on ? w.load / w.staticLoad : 0;
      const wear = loose && w.gravelFraction >= 0 ? SURF_WORK[2] + (SURF_WORK[3] - SURF_WORK[2]) * w.gravelFraction : SURF_WORK[w.surface];
      const work = Math.min(WORK_CAP * clamp(w.slip / SLIDE[0], 1, SLIDE[1]), loadK * Math.min(1, w.slip) * v * Math.hypot(w.slipRatio, Math.tan(w.slipAngle))) * wear;
      ty.temp[i] += (tyreHeat(c, work, loadK * v / ty.flexRef, water) - ty.temp[i]) * move;
      if (!ty.wear) continue;
      if (on) ty.wear[i] = Math.min(1, ty.wear[i] + (ROLL * speed / ty.paceSpeed + (1 - ROLL) * work / WORK_REF) * hotWear(c, ty.temp[i]) * wetK);
      ty.dirt[i] = saturate(ty.dirt[i] + (on && loose ? dt / DIRT[1] : -dt * Math.min(1, speed / 30) / DIRT[2]));
    } else if (!ty.wear) continue;
    ty.grip[i] = tyreGrip(c, ty.temp[i], ty.wear[i], water, ty.dirt[i]);
    w.gripScale = w.gripBase * ty.grip[i];
  }
  if (ty.wear) ty.k = Math.min(ty.grip[0] + ty.grip[1], ty.grip[2] + ty.grip[3]) / 2;
}

export { COMPOUNDS, COMPOUND_IDS, START_TEMP, FLOOR as TYRE_FLOOR, wetShare, tyreGrip, tyreHeat, tyreState, wearScale, pickCompound, thermalSet, fitTyres, updateTyres };
