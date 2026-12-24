// Wheels of the RB17, and the brakes and arch liners that stay with the car.
// A wheel is built round its own hub with the outer face towards +w. The game draws it on either side of the car.
import { CarMesh } from './cad.js';
import { addTyre } from './wheelTyre.js';
import { addRim } from './wheelRim.js';
import { addCentreLock } from './wheelLock.js';
import { addBrakes, addDisc } from './wheelBrakes.js';
import { addWheelArches } from './wheelArches.js';

function buildWheelMesh(isRear) {
  const mesh = new CarMesh();
  addTyre(mesh, isRear);
  addRim(mesh, isRear);
  addCentreLock(mesh, isRear);
  addDisc(mesh, isRear);
  return mesh.build();
}

function addWheelhouseAndBrakes(mesh) {
  addWheelArches(mesh);
  addBrakes(mesh, false);
  addBrakes(mesh, true);
}

export { buildWheelMesh, addWheelhouseAndBrakes };
