// Fixed-tick instruments. No changes to the setup, fuel mass or tyre forces.
import { clamp } from '../core/math.js';
import { COMPOUNDS, START_TEMP, pickCompound, thermalSet, tyreState, updateTyres } from '../sim/compound.js';
import { AIR_DENSITY, G } from '../sim/params.js';

const STINT_MJ = 896;  // WEC D29, Le Mans 2025. Reference only, at every circuit.

// Willans line fitted to the EPA ALPHA 2.694 L turbo V6, scaled to 2.992 L.
// Brake torque includes coast drag. Add losses to recover indicated torque.
// Cap enrichment outside the donor's load range. Petrol LHV ~32 MJ/L.
function litresPerSecond({ combustionTorque: T, rpm, engW, shiftTimer, throttle, _locked }) {
  if (shiftTimer > 0 || (_locked && (throttle === 0 || T === 0))) return 0;
  const indicated = Math.max(0, T + 26 + 9.7e-7 * rpm * rpm);
  return indicated * engW * (1 + clamp((T - 280) * .001, 0, .2)) / (.4 * 32e6);
}

// Sealed tyre. Convert the nominal hot fill to absolute bar and Kelvin.
// Gauge pressure rises on climbs as the outside pressure falls by ρgΔh.
function pressure(T, id, rise = 0) {
  const hot = id === 'wet' ? 55 : id === 'inter' ? 70 : 80;
  return (1.75 + 1.01325) * (273.15 + T) / (273.15 + hot) - 1.01325 + AIR_DENSITY * G * 1e-5 * rise;
}

function instruments({ player: car, weather, difficulty, track }, raceSeconds) {
  const wx = {}, gt3 = car.model?.id === 'ferrari_296gt3', lmh = car.p.carClass === 'lmh';
  // A single forecast set for sessions without wear.
  const fallback = car.tyres ? null : thermalSet(car.p, COMPOUNDS[pickCompound({
    raceSeconds, difficulty, water: t => weather.sample(t, wx).water,
  })]);
  return { fallback, weather: wx, interval: 0, lmh, gt3, locks: gt3 ? new Float32Array(4) : null, lockMask: 0,
    gas: gt3 || lmh ? new Float64Array(4).fill(START_TEMP) : null, height: track?.py?.[0] ?? 0,
    used: 0, atLine: 0, last: 0, prediction: 0, laps: 0, net: 0, shaftKW: 0 };
}

function measure(d, race, dt) {
  const c = race.player, metered = d.gt3 || d.lmh, crossed = metered && c.lapsDone > d.laps;
  if ((!metered && !d.fallback) || (race.phase !== 'racing' && !c.finished) || (c.runner && c.runner.state !== 'away')) return;
  if (d.gt3) {
    // Hold a loaded, moving wheel's lock for 120 ms, independently of ABS.
    d.lockMask = 0;
    for (let i = 0; i < 4; i++) {
      const w = c.wheels[i], locked = w.onGround && w.load > 0 && w.vl > 5 && w.omega * w.radius < .4 * w.vl;
      d.locks[i] = locked ? .12 : Math.max(0, d.locks[i] - dt);
      if (d.locks[i]) d.lockMask |= 1 << i;
    }
  }
  if (metered && c.lap > 0 && (!c.finished || crossed)) {
    // Stop the stint at the line. The other sensors stay live on the cooldown lap.
    const flow = d.lmh ? 1e-6 * Math.max(0, c.shaftPower) : litresPerSecond(c);
    const after = clamp(race.time - c.lapStart, 0, dt);
    if (crossed) {
      d.used += flow * (dt - after);
      d.last = d.used - d.atLine;
      d.prediction = d.laps ? (d.prediction + d.last) * .5 : d.last;
      d.atLine = d.used; d.laps = c.lapsDone;
    }
    if (!c.finished) d.used += flow * after;
  }
  // The driver's power channel averages signed work across a display sample.
  if (d.lmh) d.net += c.shaftPower * dt;
  const interval = d.interval += dt;
  if (interval < 1 / 30) return;
  d.interval = 0;
  if (d.lmh) { d.shaftKW = d.net / (1000 * interval); d.net = 0; }
  const tyre = c.tyres || d.fallback;
  if (!c.tyres) updateTyres(c, interval, race.weather.sample(race.time, d.weather).water, tyre);
  if (!d.gas) return;
  // Effective liner and cavity lag keeps brief tread spikes off the pressure sensor.
  const k = -Math.expm1(-interval / 32);
  for (let i = 0; i < 4; i++) d.gas[i] += (tyre.temp[i] - d.gas[i]) * k;
}

function readings(d, c) {
  const t = c.tyres || d.fallback, p = c.p, rise = (c.pos?.[1] ?? d.height) - d.height;
  const tread = Array(4), heat = Array(4), brakes = Array(4), gauges = d.gas && Array(4);
  for (let i = 0; i < 4; i++) {
    tread[i] = t.temp[i]; heat[i] = tyreState(t.compound, tread[i]); brakes[i] = c.wheels[i].brakeTemp;
    if (gauges) gauges[i] = pressure(d.gas[i], t.compound.id, rise);
  }
  return {
    bias: 100 * p.brakeTorqueF / (p.brakeTorqueF + p.brakeTorqueR), tc: c.assists.tc, abs: c.assists.abs,
    pressure: gauges, tread, heat, brakes, last: d.last, prediction: d.prediction, laps: c.lapsDone,
    motorKW: (c.motorPower - c.regenPower) / 1000, shaftKW: d.shaftKW,
    fuel: d.gt3 ? d.used : null, remaining: d.lmh ? STINT_MJ - d.used : null,
  };
}

export { STINT_MJ, instruments, measure, readings, litresPerSecond, pressure };
