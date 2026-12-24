// The rear of the car: floor and diffuser, crash structure, tail and wing.
import { addBayActuator } from './bayActuator.js';
import { addCrashBox, RAIN_LENS } from './crashBox.js';
import { addFloor } from './floor.js';
import { addTailShell } from './tailShell.js';
import { addTailWing } from './tailWing.js';

function addRear(mesh) {
  addFloor(mesh);
  addCrashBox(mesh);
  addBayActuator(mesh);
  addTailShell(mesh);
  addTailWing(mesh);
}

export { addRear, RAIN_LENS };
