#!/usr/bin/env node
// What the Arête weighs and where: a budget of its parts, each with the place of its middle and its size, from which follow the weight on
// the front wheels, the height of the centre of gravity and the moments of inertia that src/sim/arete.js uses.   mass.mjs [--table]
// Weights are estimates for a GT3 car on an aluminium tub with carbon skins; the rules set the least a wheel may weigh (9.0 and 9.5 kg).
// [name, kg, s aft, h up, length, width, height] in metres; the frame is the car's, its middle half way between the axles.
const PARTS = [
  ['tub, subframes and crash boxes', 188, -.10, .36, 3.0, 1.3, .6], ['roll cage', 44, -.25, .70, 1.5, 1.2, .9],
  ['carbon skins: nose, doors, quarters, roof, engine cover', 64, -.10, .72, 4.3, 1.9, .8], ['floor and splitter', 34, -.35, .09, 3.9, 1.9, .03], ['diffuser', 9, 1.70, .20, 1.1, 1.3, .2],
  ['rear wing and its posts', 13, 2.05, 1.05, .4, 1.8, .4], ['screens and lamps', 21, -.75, .80, 1.8, 1.4, .5],
  ['engine, dressed', 168, .86, .43, .62, .62, .55], ['exhaust', 17, 1.45, .45, .9, .9, .3], ['airbox, throttles, intake', 11, .85, .80, .6, .6, .2], ['oil tank, dry sump, 11 kg of oil', 24, .55, .40, .3, .4, .5],
  ['gearbox, clutch, differential', 88, 1.42, .33, .7, .45, .4], ['driveshafts', 15, 1.35, .35, .1, 1.3, .1],
  ['radiator, ducts and 14 kg of water', 41, -1.55, .33, .9, 1.4, .3], ['gearbox and engine oil coolers', 9, 1.0, .55, .6, 1.6, .3],
  ['tank, pumps and lines', 26, .42, .38, .35, 1.0, .45],
  ['front suspension, uprights, steering rack', 62, -1.33, .33, .5, 1.4, .3], ['rear suspension and uprights', 58, 1.33, .36, .5, 1.4, .3],
  ['front discs and calipers', 41, -1.36, .34, .4, 1.55, .4], ['rear discs and calipers', 31, 1.36, .355, .35, 1.55, .35],
  ['front wheels and tyres', 43, -1.35, .34, .68, 1.72, .68], ['rear wheels and tyres', 47, 1.35, .355, .71, 1.72, .71],
  ['battery, loom, boxes and sensors', 37, -.45, .28, 1.6, .8, .3], ['seat, belts, pedals, wheel, dash', 38, -.35, .48, 1.2, .9, .6],
  ['air conditioning, drink, extinguisher', 17, -.15, .25, 1.0, .8, .2], ['air jacks', 12, .10, .25, 2.4, .8, .3], ['paint, bolts, brackets, seals', 27, 0, .45, 3.8, 1.7, .8],
], GROWTH = .05;            // what a design gains by the time it races
// What hangs at the wheels stands on both sides of the car, not across it: its width counts by √3.
for (const p of PARTS) if (/^(front|rear) (sus|disc|wheel)/.test(p[0])) p[5] = (p[0].includes('sus') ? 1.35 : 1.716) * Math.sqrt(3);
const DRIVER = ['driver with helmet and suit', 80, -.30, .52, 1.1, .5, .7], FUEL = ['20 kg of fuel', 20, .42, .25, .35, .8, .12], WHEELBASE = 2.70;
function weigh(parts) {
  const m = parts.reduce((t, p) => t + p[1], 0), mean = k => parts.reduce((t, p) => t + p[1] * p[k], 0) / m, s = mean(2), h = mean(3);
  const about = (a, b, offsets) => parts.reduce((t, p) => t + p[1] * ((p[a] ** 2 + p[b] ** 2) / 12 + offsets(p[2] - s, p[3] - h)), 0);
  return { mass: m, front: .5 - s / WHEELBASE, height: h, pitch: about(4, 6, (x, z) => x * x + z * z), yaw: about(4, 5, x => x * x), roll: about(5, 6, (x, z) => z * z) };
}
const car = PARTS.map(([name, kg, ...rest]) => [name, kg * (1 + GROWTH), ...rest]), show = (name, r) => console.log(`${name}: ${r.mass.toFixed(0)} kg, ${(100 * r.front).toFixed(1)} % on the front wheels, centre of gravity ${r.height.toFixed(3)} m up, inertia pitch ${r.pitch.toFixed(0)}, yaw ${r.yaw.toFixed(0)}, roll ${r.roll.toFixed(0)} kg m2`);
if (process.argv.includes('--table')) for (const [name, kg] of car) console.log(kg.toFixed(0).padStart(4), name);
show('with oil and water', weigh(car)); show('dry', { ...weigh(car), mass: weigh(car).mass - 25 * (1 + GROWTH) }); show('with driver and fuel', weigh([...car, DRIVER, FUEL]));
