// Tyre compounds: how a set grips, warms up and wears over a race. A race with tyres on (sim/race.js opts.tyres) fits
// every car with one set for the whole distance (the circuits have no drivable pit lane), so the choice is made on
// the grid: against the race's length, the pace the driver means to hold, and the sky.
//
//  - Three slicks. Soft is the tyre the cars are tuned around (grip 1); Medium and Hard give a little of it away and
//    last longer. Lives are in standard races of the circuit for a tyre worked as a Pro rival's are on average; the
//    hardest-worked of a car's four wears about a quarter faster, so at that pace a Soft's is going off as a
//    standard race ends, a Medium's lasts half as long again and a Hard's more than twice. A Legend's pace works them
//    half as hard again, a Rookie's half as hard. Longer races wear more slowly (wearScale), so the hard tyre still sees the
//    flag; a sprint is a soft-tyre race.
//  - Two treaded tyres for the rain. The weather already takes the grip the water costs the right tyre off every
//    car (sim/weather.js gripOf); wet[] is each compound's share of that against the water on the track: a slick
//    holds on while the track is only damp and falls away past that, an Intermediate is the tyre from damp to wet
//    through, a Wet the one for standing water. On a dry track their tread blocks squirm: they overheat and wear fast.
//    Water between rubber and road spares every tyre some of its wear, though the cars slide more on it.
//  - Each tyre has one temperature, driven by the work it does sliding (work) and the load it carries at speed
//    (flex), cooled by the track and by water: about 81 deg C round a lap at a Rookie's pace, 90 at a Pro's, 99 at a
//    Legend's, the hardest-worked tyre some 8 above that and every tyre 10 or so above its own mean out of a run of
//    corners. Below its window a compound has less grip (a cold set at the start, a
//    slick in the rain); above it less again, and it wears faster. Running on grass or gravel leaves dirt on the
//    tread that takes a few seconds of track to clean off.
//
// Per wheel and step the model reads the wheel's load, slip and speed (sim/vehicle.js) and writes wheel.gripScale,
// the factor the tyre force model already multiplies in. Traction control and Full steering's high-speed front force
// work off the same factor and follow; the aids' estimate of the lateral grip available (vehicle.js _latGrip), which
// sets the steering limit and the stability control's yaw limit, follows car.tyres.k.
// car.tyres.k is the car's grip as a share of a fresh Soft at temperature, the weaker axle's: a rival's speed plan
// follows it (race.js _weatherGrip).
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

// The compound for a race, by the grip it will average over it. o: { raceSeconds, stdSeconds (the circuit's standard
// race at this car's pace), difficulty (0..1: the pace the car will be driven at), water(t) (the water on the track
// at race time t; absent: dry), noise() (optional: a small number added per compound, so a field does not all
// agree) }. Returns the compound's id.
function pickCompound(o) {
  const scale = wearScale(o.raceSeconds, o.stdSeconds), mean = lerpAt(PACE_D, PACE_WORK, o.difficulty), N = 24;
  let best = 'medium', bestScore = -1;
  for (const id of COMPOUND_IDS) {
    const c = COMPOUNDS[id], wear = [0, 0];
    let sum = 0;
    for (let i = 0; i < N; i++) {
      const water = o.water ? o.water((i + 0.5) / N * o.raceSeconds) : 0;
      for (let j = 0; j < 2; j++) {           // the car's weaker axle: its hardest-worked tyre and that one's partner
        const work = mean * AXLE[j], T = tyreHeat(c, work, PACE_FLEX, water);
        sum += tyreGrip(c, T, wear[j], water);
        wear[j] = Math.min(1, wear[j] + (ROLL + (1 - ROLL) * work / WORK_REF) * hotWear(c, T) * (1 - WET_WEAR * water) * scale * o.raceSeconds / N / (c.life * o.stdSeconds));
      }
    }
    // (a set that would be finished before the flag is not worth the laps it was quick for)
    const score = sum / (2 * N) - WORN_OUT[1] * smoothstep(WORN_OUT[0], 1, wear[0]) + (o.noise ? o.noise() : 0);
    if (score > bestScore) { bestScore = score; best = id; }
  }
  return best;
}

// Fits a car (sim/vehicle.js Car) with a set. o: { stdSeconds, raceSeconds (as pickCompound), lapSeconds (a lap at
// the car's pace), length (of the lap, m) }.
function fitTyres(car, id, o) {
  const c = COMPOUNDS[id], p = car.p;
  car.tyres = {
    compound: c, wear: new Float32Array(4), temp: new Float32Array(4).fill(START_TEMP), dirt: new Float32Array(4), grip: new Float32Array(4), k: 1,
    flexRef: FLEX_SPEED * (1 + aeroDownforce(p, FLEX_SPEED) / (p.mass * G)),
    lifeS: c.life * o.stdSeconds / wearScale(o.raceSeconds, o.stdSeconds), paceSpeed: o.length / o.lapSeconds,
  };
  for (const w of car.wheels) w.gripBase ??= w.gripScale;
  updateTyres(car, 0, 0);
}

// One step (dt s) of a car's set on a track holding water (0..1): each tyre's temperature, wear and dirt, then its
// grip into wheel.gripScale and the car's into car.tyres.k.
function updateTyres(car, dt, water) {
  const ty = car.tyres, c = ty.compound, wheels = car.wheels;
  const move = 1 - Math.exp(-dt * (1 + water) / TAU), speed = Math.abs(car.forwardSpeed) || 0, wetK = (1 - WET_WEAR * water) * dt / ty.lifeS;
  for (let i = 0; i < 4; i++) {
    const w = wheels[i], on = w.onGround, loose = w.surface === 2 || w.surface === 3;
    if (dt > 0) {
      const v = Math.abs(w.vl), loadK = on ? w.load / w.staticLoad : 0;
      const wear = loose && w.gravelFraction >= 0 ? SURF_WORK[2] + (SURF_WORK[3] - SURF_WORK[2]) * w.gravelFraction : SURF_WORK[w.surface];
      const work = Math.min(WORK_CAP * clamp(w.slip / SLIDE[0], 1, SLIDE[1]), loadK * Math.min(1, w.slip) * v * Math.hypot(w.slipRatio, Math.tan(w.slipAngle))) * wear;
      ty.temp[i] += (tyreHeat(c, work, loadK * v / ty.flexRef, water) - ty.temp[i]) * move;
      if (on) ty.wear[i] = Math.min(1, ty.wear[i] + (ROLL * speed / ty.paceSpeed + (1 - ROLL) * work / WORK_REF) * hotWear(c, ty.temp[i]) * wetK);
      ty.dirt[i] = saturate(ty.dirt[i] + (on && loose ? dt / DIRT[1] : -dt * Math.min(1, speed / 30) / DIRT[2]));
    }
    ty.grip[i] = tyreGrip(c, ty.temp[i], ty.wear[i], water, ty.dirt[i]);
    w.gripScale = w.gripBase * ty.grip[i];
  }
  ty.k = Math.min(ty.grip[0] + ty.grip[1], ty.grip[2] + ty.grip[3]) / 2;
}

export { COMPOUNDS, COMPOUND_IDS, START_TEMP, FLOOR as TYRE_FLOOR, wetShare, tyreGrip, tyreHeat, tyreState, wearScale, pickCompound, fitTyres, updateTyres };
