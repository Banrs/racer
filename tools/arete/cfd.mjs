#!/usr/bin/env node
// The car as the wind tunnel sees it, and one run of the tunnel.
//   cfd.mjs TUNNEL OUT_DIR [--dx .015] [--set '{"wing":{"angle":10}}'] [--ride FRONT,REAR] [--without wing,dive] [--settle 4] [--average 2.5] [--speed 60]
// Groups in the result: 1 skin, 2 floor and splitter, 3 rear wing, 4 and 5 front and rear wheels, 6 dive planes, 7 wheel houses, 8 bulkheads, 9 the radiator's duct.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { CarMesh, linspace } from '../../src/world/cars/arete/cad.js';
import { addBody, bodyHeight, skinWidth } from '../../src/world/cars/arete/body.js';
import { AERO, STANCE, addDiffuser, addDivePlanes, addFloor, addWing } from '../../src/world/cars/arete/aero.js';
import { addWheelHouses, addWheelsInPlace } from '../../src/world/cars/arete/wheels.js';
import { addRear } from '../../src/world/cars/arete/rear.js';
import { addBrowSeal, addFrontDuct, addInlet, addIntakeRoof, addLamps, addScales, addVentWalls } from '../../src/world/cars/arete/shell.js';
import { DOORS, PKG, TAIL } from '../../src/world/cars/arete/form.js';
import { writeCar } from './mesh.mjs';
const [tunnel, out, ...rest] = process.argv.slice(2), option = (name, other) => (rest.includes('--' + name) ? rest[rest.indexOf('--' + name) + 1] : other);
for (const [part, values] of Object.entries(JSON.parse(option('set', '{}')))) Object.assign(AERO[part], values);
const without = option('without', '').split(','), mesh = new CarMesh(), group = (id, name, add) => { if (without.includes(name)) return; mesh.curPart = id; add(); mesh.curPart = 0; };
const mirror = ([s, w, h]) => [s, -w, h];
const wall = (corners, normal) => { const id = corners.map(p => mesh.v(p, normal, 0)); mesh.quad(...id); };
group(1, 'body', () => { addBody(mesh); addLamps(mesh, mesh); addScales(mesh); addInlet(mesh); addRear(mesh, { bare: true }); });
group(9, 'duct', () => { addBrowSeal(mesh); addFrontDuct(mesh); addIntakeRoof(mesh); addVentWalls(mesh); });
group(2, 'floor', () => { addFloor(mesh, { part: 2 }); mesh.curPart = 2; addDiffuser(mesh); });
group(3, 'wing', () => addWing(mesh, { part: 3 }));
group(6, 'dive', () => addDivePlanes(mesh));
group(7, 'houses', () => addWheelHouses(mesh, skinWidth, bodyHeight));
addWheelsInPlace(mesh, [4, 5]);
// Bulkheads ahead of the cabin and behind it, and the engine and gearbox.
group(8, 'walls', () => {
  const front = linspace(.075, .74, 24).map(h => [-1.075, skinWidth(-1.075, h) - .003, h]); for (let i = 1; i < front.length; i++) wall([mirror(front[i - 1]), front[i - 1], front[i], mirror(front[i])], [-1, 0, 0]);
  for (const side of [-1, 1]) wall([[-1.075, side * .897, .070], [-.90, side * .897, .070], [-.90, side * .897, .165], [-1.075, side * .897, .165]], [0, side, 0]);      // the foot of the sill, behind the front wheel
  const skin = linspace(.5333, 1, 14).map(v => DOORS.frame(.55, v).p); skin.push([.55, skin.at(-1)[1], .075]); for (let i = 1; i < skin.length; i++) wall([[.55, -skin[i][1], skin[i][2]], [.55, skin[i][1], skin[i][2]], [.55, skin[i - 1][1], skin[i - 1][2]], [.55, -skin[i - 1][1], skin[i - 1][2]]], [1, 0, 0]);
  for (const side of [-1, 1]) wall([DOORS.frame(.55, .63).p, TAIL.frame(.55, .575).p, TAIL.frame(.55, .5333).p, DOORS.frame(.55, .52).p].map(([s, w, h]) => [s, side * w, h]), [1, 0, 0]);
  wall([[.55, -skin[0][1], skin[0][2] - .004], [.55, skin[0][1], skin[0][2] - .004], [.62, .50, 1.13], [.62, -.50, 1.13]], [1, 0, 0]);
  if (rest.includes('--blank')) for (const side of [-1, 1]) wall([[.80, side * .60, .10], [.80, side * 1.03, .10], [.80, side * 1.03, .80], [.80, side * .60, .80]], [-1, 0, 0]);
  const box = (s0, s1, w, h0, h1) => { const c = [[s0, h0], [s1, h0], [s1, h1], [s0, h1]]; c.forEach(([s, h], i) => { const [t, k] = c[(i + 1) % 4]; wall([[s, -w, h], [s, w, h], [t, w, k], [t, -w, k]], [k - h, 0, s - t]); }); for (const side of [-1, 1]) wall(c.map(([s, h]) => [s, side * w, h]), [0, side, 0]); };
  box(.60, 1.12, .30, .11, .72); box(1.12, 1.72, .19, .14, .46);
});
mkdirSync(out, { recursive: true });
writeCar(`${out}/car.bin`, mesh.build());
const dx = +option('dx', .015), F = PKG.tyreF, R = PKG.tyreR, ride = option('ride', STANCE.join()).split(',').map(Number);
const config = { mesh: `${out}/car.bin`, dx, speed: +option('speed', 60), length: 4.6, settle: +option('settle', 4), average: +option('average', 2.5), half: true,
  domain: [-7.2, 14.4, 6, 6], boxes: [[-4.2, 7.8, 2.4, 2.64], [-2.88, 3.36, 1.32, 1.44], ...(dx <= .0125 ? [[-2.52, 2.88, 1.14, 1.40]] : [])], axles: [PKG.sFront, PKG.sRear], ride,
  wheels: [[4, PKG.sFront, F.radius, F.radius], [5, PKG.sRear, R.radius, R.radius]], porous: [[-1.86, -1.76, 0, .74, .10, .42], ...(rest.includes('--open') ? [] : [[.80, .90, .62, 1.03, .10, .80]])], resistance: 9 / 2 / (.10 / dx),      // the radiator, and the coolers in the side intakes: each takes 9 dynamic pressures of the air through it
  solid: [[0, .3, .5, -2.42, 1.0, 0, 1.06, .04, 1.20], [-1.30, .1, .35, -2.42, 1.0, 0, 1.06, .04, 1.20]], slices: [.02, .45, .86], look: rest.includes('--look') ? 1 : 0 };      // --look: only lays the car on the cells and reports what leaks
writeFileSync(`${out}/config.json`, JSON.stringify(config));
try { console.log(execFileSync(tunnel, [`${out}/config.json`, out], { encoding: "utf8" }).trim()); } catch (e) { console.log(e.stdout, e.stderr); process.exit(1); }
if (config.look) process.exit(0);
const r = JSON.parse(readFileSync(`${out}/result.json`)), names = { 1: 'skin', 2: 'floor', 3: 'wing', 4: 'wheels F', 5: 'wheels R', 6: 'dive', 7: 'houses', 8: 'walls', 9: 'duct' };
const down = -r.ClA; console.log(`downforce ClA ${down.toFixed(2)} (front ${(100 * r.front / r.ClA).toFixed(0)} %), CdA ${r.CdA.toFixed(3)}, L/D ${(down / r.CdA).toFixed(2)}, area ${r.frontal.toFixed(2)}`);
console.log(Object.entries(r.groups).map(([k, [d, l]]) => `${names[k] ?? k}: drag ${d.toFixed(3)} down ${(-l).toFixed(2)}`).join(' | '));
