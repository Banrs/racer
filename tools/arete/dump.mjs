#!/usr/bin/env node
// Writes the car, or some of it, for render.py and the wind tunnel.
//   dump.mjs OUT.bin [--only clip,bonnet] [--parts body,floor,diffuser,dive,wing,...] [--each]
import { CarMesh } from '../../src/world/cars/arete/cad.js';
import { addBody, bodyHeight, skinWidth } from '../../src/world/cars/arete/body.js';
import { addDiffuser, addDivePlanes, addFloor, addWing } from '../../src/world/cars/arete/aero.js';
import { addBrakes, addWheelHouses, addWheelsInPlace } from '../../src/world/cars/arete/wheels.js';
import { addShell } from '../../src/world/cars/arete/shell.js';
import { addCabin } from '../../src/world/cars/arete/cabin.js';
import { addFittings } from '../../src/world/cars/arete/fittings.js';
import { addRear } from '../../src/world/cars/arete/rear.js';
import { writeCar } from './mesh.mjs';
const [out, ...rest] = process.argv.slice(2), option = name => (rest.includes(name) ? rest[rest.indexOf(name) + 1].split(',') : null), only = option('--only');
const PARTS = { body: m => addBody(m, only), floor: addFloor, diffuser: addDiffuser, dive: addDivePlanes, wing: addWing, wheels: m => addWheelsInPlace(m), brakes: addBrakes, shell: m => addShell(m, m), rear: m => addRear(m), houses: m => addWheelHouses(m, skinWidth, bodyHeight), cabin: m => addCabin(m), fittings: addFittings };
if (rest.includes('--each')) {           // names the panel at fault
  for (const name of ['clip', 'fascia', 'bonnet', 'flank', 'door', 'quarter', 'visor', 'pillar', 'frame', 'window', 'wedge', 'roof']) {
    const t = Date.now(), m = new CarMesh();
    try { addBody(m, [name]); console.log(name, m.i.length / 3, 'triangles', Date.now() - t, 'ms'); } catch (e) { console.log(name, 'FAILED', e.message, e.stack.split('\n')[1]); }
  }
} else { const m = new CarMesh(); for (const name of option('--parts') ?? Object.keys(PARTS)) { const n = m.i.length; PARTS[name](m); console.log(name, (m.i.length - n) / 3, 'triangles'); } writeCar(out, m.build()); }
