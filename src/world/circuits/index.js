// Circuit definitions include identity, credits, default laps and official length.
// Procedural layouts supply segments, elevation, widths, runoff, barriers, kerbs,
// grid and sectors. prepareCircuit supplies edges, timing axis, pits, bends and
// surfaces for surveys. env and venue place scenery around either layout.
// Stations are metres or [segment id, offset in metres, 'start' | 'end'].
import { ARVENNE } from './arvenne.js';
import { SARTHE } from './sarthe.js';
import { SPA } from './spa.js';
import { NORDSCHLEIFE, NURBURGRING_24H } from './nurburgring.js';

const CIRCUITS = [ARVENNE, SARTHE, SPA, NORDSCHLEIFE, NURBURGRING_24H];
const DEFAULT_CIRCUIT = ARVENNE.id;

function circuitById(id) {
  const c = CIRCUITS.find((k) => k.id === id);
  if (!c) throw new Error('unknown circuit ' + id);
  return c;
}

export { CIRCUITS, DEFAULT_CIRCUIT, circuitById };
