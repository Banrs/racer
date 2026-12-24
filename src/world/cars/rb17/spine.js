// Everything behind the roof's rear joint: engine cover, duct with louvres and fin, and the tailpipe.
import { addDuct, addFin } from './duct.js';
import { creaseEdge } from './ductShape.js';
import { addEngineCover } from './engineCover.js';
import { addTailpipe } from './tailpipe.js';

function addSpine(mesh) {
  addEngineCover(mesh);
  addDuct(mesh);
  addFin(mesh);
  addTailpipe(mesh);
}

export { addSpine, creaseEdge };
