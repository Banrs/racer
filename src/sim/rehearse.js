// A race nobody sees, run in small slices while a circuit is being built, so that the one that counts starts at full speed.
// Without it the first ten seconds of a race cost five times what they should: the engine has no fast code yet for the cars
// and their drivers, or throws away what it has the first time a car brakes hard or a wheel locks. It also works out the
// racing lines, which are kept with the circuit.
import { inPieces } from '../core/pieces.js';
import { Race } from './race.js';

const LAUNCH = 2, LAP = 4, CARS = 8, SLICE = 4;                      // s, s, and ms at a stretch
const FULL = { steer: 0, throttle: 1, brake: 0, handbrake: 0, boost: false };

// The engine keeps a field that has only held whole numbers differently from one that holds fractions. When one changes over,
// its object changes shape, and all the code compiled for the old shape is thrown away. A field of cars with a fraction
// everywhere shows it the last shape first.
const halve = (o) => { for (const k in o) if (typeof o[k] === 'number') o[k] += 0.5; };
function cast(race) {
  for (const { ai, wheels, input, aero } of race.cars) [ai, input, aero, ...wheels].forEach(halve);
  race.cars.forEach(halve); halve(race);
  return race;
}

// models: the cars that will race. rest(): lets the page draw. Resolves to what must be kept for as long as races are run
// there, or the shapes are forgotten.
async function rehearse(track, models, rest) {
  const field = (more) => inPieces(Race.building({ track, carCount: CARS, playerSlot: 0, models: Array.from({ length: CARS }, (_, i) => models[i % models.length]), ...more }));
  const mould = cast(await field());
  for (const [how, seconds] of [[{ start: 'standing' }, LAUNCH], [{ flyingStart: { distance: 300 } }, LAP]]) {
    const race = await field(how);
    for (let left = seconds * 60, t = performance.now(); left > 0;) {
      race.step(1 / 60, race.phase === 'racing' ? null : FULL); race.clearEvents();
      if (race.phase === 'racing') left--;
      if (performance.now() - t > SLICE) { await rest(); t = performance.now(); }
    }
  }
  return mould;
}

export { rehearse };
