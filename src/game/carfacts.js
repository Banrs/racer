// What the garage says about a car: figures worked out from the parameters its race runs on (sim/params.js), so they are
// the simulation's and never a brochure's, and the group it is listed under. A new car needs nothing here.
import { carParams, modelClass } from '../sim/race.js';
import { G, RAD_TO_RPM, engineTorque, aeroDownforce } from '../sim/params.js';

// The groups in the order the garage lists them; a class it does not know comes after them under its own name.
const CLASSES = [['f1', 'Formula 1', 'F1'], ['lmh', 'Le Mans Hypercar', 'Le Mans'], ['gt3', 'GT3', 'GT3'], ['track', 'Track hypercar', 'Track']];
const classOf = (car) => CLASSES.find(([id]) => id === car.class) ?? [car.class, String(car.class).toUpperCase(), String(car.class).toUpperCase()];
const className = (car) => classOf(car)[1];
// The class a car without figures of its own is driven as, or ''
const drivesAs = (car) => (modelClass(car) === car.class ? '' : className({ class: modelClass(car) }));
// [{ label, cars }]
function carGroups(cars) {
  const ids = [...new Set([...CLASSES.map(([id]) => id), ...cars.map((c) => c.class)])];
  return ids.map((id) => cars.filter((c) => c.class === id)).filter((list) => list.length).map((list) => ({ label: classOf(list[0])[2], cars: list }));
}

const HP = 745.7, REF_SPEED = 250 / 3.6;       // (W in a mechanical horsepower; the speed the downforce is given at)
// Peak engine power (W) and the engine speed it comes at, from the torque curve up to the limiter.
function peakPower(p) {
  let power = 0, at = 0;
  for (let rpm = p.idleRpm; rpm <= p.redline; rpm += 25) {
    const w = engineTorque(p, rpm) * rpm / RAD_TO_RPM;
    if (w > power + 1) { power = w; at = rpm; }
  }
  return { power, rpm: at };
}
function carFacts(car) {
  const p = carParams(car), { power, rpm } = peakPower(p), motor = p.boostPower, X = p.activeAero;
  const trims = X.ClALow !== p.aero.ClA || X.CdALow !== p.aero.CdA;
  return {
    engineKW: power / 1000, motorKW: motor / 1000, totalHp: (power + motor) / HP, powerRpm: rpm,
    mass: p.mass, dryMass: p.vehicleMass, driverMass: p.driverMass, fuelMass: p.fuelMass, gears: p.gears.length,
    allWheel: motor > 0 && p.motorAxle === 'front', hybrid: motor > 0, storeMJ: motor > 0 ? p.boostCapacity / 1e6 : 0, activeAero: trims, airBrake: !!X.airBrakeCdA,
    downforceKg: aeroDownforce(p, REF_SPEED) / G,
  };
}
// The same as the page writes it: [label, figure, unit, detail].
function factRows(car) {
  const f = carFacts(car), n = (x, step = 1) => (Math.round(x / step) * step).toLocaleString('en-GB');
  return [
    ['Power', n(f.totalHp), 'hp', f.hybrid ? `${n(f.engineKW)} kW engine + ${n(f.motorKW)} kW electric` : `${n(f.engineKW)} kW at ${n(f.powerRpm, 50)} rpm`],
    ['Weight', n(f.mass), 'kg', `${n(f.dryMass)} kg car, ${n(f.driverMass)} kg driver, ${n(f.fuelMass)} kg fuel`],
    ['Drive', f.allWheel ? 'All-wheel' : 'Rear', '', `${f.gears}-speed gearbox${f.allWheel ? ', electric front axle' : ''}`],
    ['Hybrid', f.hybrid ? 'Yes' : 'No', '', f.hybrid ? `${n(f.storeMJ, 0.5)} MJ store` : 'Engine only'],
    ['Active aero', f.activeAero ? 'Yes' : 'No', '', f.activeAero ? (f.airBrake ? 'Moving wings and air brake' : 'Moving wings') : 'Fixed wings'],
    ['Downforce', n(f.downforceKg, 10), 'kg', 'At 250 km/h'],
  ];
}

export { className, drivesAs, carGroups, carFacts, factRows };
