// The circuits the game can race on. Each definition is one plain object:
//   id, name, shortName, blurb, laps (default race length), officialLength,
//   credits (attribution lines shown with the circuit),
//   layout { startHeadingDeg, closeWith, closeIterations, exactHeading, segments, elev, elevInterp, elevSmooth,
//     elevPasses, bank, datum } for procedural circuits. For surveys,
//   prepareCircuit loads the paired edges, timing axis, road, pits,
//   named bends and surface fields into def.course.
//   Procedural circuits also supply
//   halfWidth, widths, zoneDefault, zones ([{ side, from, to, runoff, width, barrier ('armco' | 'wall' | 'wallFence' |
//     'tires' | 'pitwall' | 'none': no barrier drawn), step (the barrier steps at `from`: the run before ends there) }]),
//   kerbs, kerbScheme ('redWhite' | 'redYellow' | 'yellowBlue'), kerbSchemes
//   ([{ side, from, to, scheme }]), sectors, formationDistance, straightModeZones, startGrid,
//   env (terrain shape and texture extents, vegetation, lake, building sites), venue (trackside dressing: pits,
//   bridges [position, sign, kind], gantries [position, clearance] for surveyed overhead portals, ...), signs.
// Positions along the lap are [segment id, offset m, 'start' | 'end'] or a station in metres.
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
