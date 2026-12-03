// Hybrid energy management: the automatic deployment map shared by every car (the AI drivers, and the human's car
// with the automatic mode on). Manual deployment (Overtake, the boost button) bypasses it.
//
// A joule spent at speed u raises the speed by dv = dE / (m u), and the car keeps that gain until the next braking
// point, L metres on, saving dt ~ L dv / u^2 = L dE / (m u^3). So energy is worth L / (m u^3) seconds per joule: most
// early on a long straight out of a slow corner, least near the top speed or just before a braking zone. With a lap's
// harvest as the budget, the quickest plan spends it where that value is highest, i.e. above a threshold. The
// threshold rises as the store empties (and falls as it fills), so the charge settles where deployment matches
// harvesting with no reserve: on a harvest-poor lap the car keeps its energy for its best straights, and it never
// runs the store full (wasting regen) or empty unless it is pushed there by hand.
// Deployment needs full throttle, and it is held to the torque the rear tyres can take beyond the engine's: where the
// engine alone is traction-limited (out of slow corners) a joule of deployment only displaces engine work.
import { saturate, smoothstep } from '../core/math.js';
import { SURFACE, tireMu, driveRatio } from './tire.js';

const MIN_SPEED = 20;   // m/s: below this the car is traction-limited anyway (and u^3 would blow up)

// Lap time a megajoule buys here (s/MJ).
function deployValue(car, line) {
  const u = Math.max(car.forwardSpeed, MIN_SPEED);
  return line.runAt(car.s) * 1e6 / (car.p.mass * u * u * u);
}

// Share of the motor's drive (at the map's power, scale x the full rating) the rear tyres can take on top of the
// engine's at full throttle, 0..1: traction control's capacity estimate when it runs, else the tyres' straight-line
// peak.
function tractionRoom(car, scale) {
  const W = car.wheels;
  let cap = car._tcCap;
  if (!(cap > 0)) {
    const mean = 0.5 * (Math.max(0, W[2].load) + Math.max(0, W[3].load));
    cap = 0;
    for (let i = 2; i < 4; i++) {
      const w = W[i]; if (!(w.load > 0)) continue;
      cap += tireMu(car.tire, w.load) * SURFACE[w.surface].mu * w.gripScale * car.gripScale * driveRatio(car.tire, mean) * w.load;
    }
  }
  const motor = scale * car._driveDemand(0, 1);
  return motor > 0 ? saturate((0.97 * cap - car._driveDemand(1, 0)) / motor) : 0;
}

// Share of the automatic map's power to deploy now, 0..1 (scale: the map's power over the motor's rating).
function autoDeploy(car, line, scale = 1) {
  const E = car.boostEnergy;
  if (!(E > 0)) return 0;
  const traction = Math.min(tractionRoom(car, scale), smoothstep(0.7, 0.9, car.tcF ?? 1));
  if (!line || car.s === undefined) return traction;
  const q = (1 - E) / E;                       // 1 with the store half full, 0 full, unbounded empty
  const threshold = car.p.deploy.value * q * q;
  return threshold > 0 ? traction * smoothstep(0.75, 1.25, deployValue(car, line) / threshold) : traction;   // full: spend
}

export { deployValue, tractionRoom, autoDeploy };
