// IGN terrain and structures, aligned to the finish stripe.
// The two chicanes and the public road lanes use the race configuration.
import { SARTHE_HEIGHTS } from './sarthe_terrain.js';
import { SARTHE_STRUCTURES } from './sarthe_structures.js';
import { SARTHE_OVERHEAD } from './sarthe_overhead.js';

const ST = SARTHE_STRUCTURES;
// Grandstands (src/world/trackside/grandstands.js) where the mapped stands are. s: lap positions of the ends, or from: the
// mapped stands whose lap extent it takes. dF: how far the front stands from the centre line, one distance or
// [lap position, distance] pairs; without it the front follows the mapped stands. One object for the tree-free ground
// and the structures, so both read the same (cached) plan.
const GRANDSTANDS = {
  stands: ST.stands, margin: 6,
  buildings: [
    // The mapped Tribunes 14 to 21, eight stands in a row opposite the pits, rebuilt as one: a single building along the
    // whole start straight that turns with the track into the first curve
    { name: 'Grande tribune', kind: 'grand', side: 0, s: [-14, 438], dF: [[-14, 28.5], [280, 28.5], [340, 29.5], [390, 33], [438, 37.5]] },
    { name: 'Dunlop approach', kind: 'row', side: 0, from: ['Tribune 12', 'Tribune 11', 'Tribune 10'] },
    { name: 'Tribune 23', kind: 'row', side: 0, s: [-296, -222] },             // follows the mapped stand, whose far corner meets the barrier; ends within the remap's ~2 m
    { name: 'Pit-side stand', kind: 'row', side: 1, s: [310, 357], dF: 30 },
    { name: 'Tribune 9', kind: 'slim', side: 0, s: [899, 946], dF: [[899, 53.7], [946, 46]] },
    { name: 'Tribune 8', kind: 'terrace', side: 0, s: [970, 1036], dF: 50.7 },
    { name: 'Tribunes 4 to 7', kind: 'low', side: 0, from: ['Tribune 7', 'Tribune 6', 'Tribune 5', 'Tribune 4'] },
    { name: 'Tribune 3', kind: 'bank', side: 0, s: [1252, 1300], dF: 69.3 },
    { name: 'Tribune 1', kind: 'bank', side: 0, s: [1576, 1622], dF: 38.7 },
  ],
  // The club's own plans, shown with the setting Future buildings (track.showPlanned): the spectators' bank by the chapel,
  // over the Esses (2027), and the two stands it announced opposite the karting track as one, inside the bend before its corner
  planned: [
    { name: 'Butte de la Chapelle', kind: 'bank', side: 0, s: [1346, 1506], dF: 40 },
    { name: 'Tribune du Karting', kind: 'row', side: 1, s: [12262, 12356], dF: 20 },
  ],
};


const SARTHE = {
  id: 'sarthe',
  name: 'Circuit de la Sarthe',
  shortName: 'La Sarthe',
  laps: 1,
  officialLength: 13626,
  credits: [
    'Track edges, kerbs, run-off and barriers surveyed from IGN BD ORTHO® orthophotos and race onboard footage.',
    'Road surface, terrain and woodland from IGN LiDAR HD (January 2024 survey). IGN data: Licence Ouverte / Etalab 2.0.',
    'Search guide and structure footprints © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
  ],

  kerbScheme: 'yellowBlue',
  straightModeZones: [
    // Gameplay deployment zones along the three Hunaudières straights.
    { start: 2732.1, end: 3842.1 }, { start: 4333.1, end: 5813.2 }, { start: 6574.2, end: 7459.2 }, // Hunaudières
    { start: 7819.2, end: 8349.2 }, { start: 8589.2, end: 8904.2 }, // Mulsanne to Indianapolis
    { start: 10226.3, end: 10551.3 }, // Arnage exit
  ],
  // WEC 2026, timekeeping map v3. The 3D offsets from the control
  // stripe (1900.70, 7672.13 and 144.86 m) projected into plan view.
  sectors: [1899.73,7670.75],
  formationDistance: 560, flyingDistance: 730,
  // the start gantry where the LiDAR shows it (sarthe_overhead.js)
  startGrid: { start: 144.85, poleBar: 134.55, rowGap: 16, poleSide: 1, gantry: SARTHE_OVERHEAD.start },

  // ---- world
  env: {
    kind: 'country',
    // FAR 2048^2 over 24.576 km (12 m texels). NEAR 2592^2 over 6.912 km (2.67 m texels, 18 per 48 m quadtree leaf,
    // aligned to the leaf grid): the whole 2.7 x 5.4 km loop plus the 7 % blend margin; the road mesh carries the
    // corridor out to 3 m behind the barriers, so the near map only has to meet it there. Forest mask 2048^2 (3.4 m)
    // so hedgerows survive.
    heightfield: { ...SARTHE_HEIGHTS },
    terrain: { center: [1354, 1359], farSize: 24576, farRes: 2048, nearSize: 6912, nearRes: 2592, forestRes: 2048, leafSize: 48, levels: 10 },
    lake: null,
    // the coarser near map meets the corridor mesh further out: the mesh reaches 5 m behind the barrier and dips
    // 0.35 m at its edge into the terrain, which ducks under it only up to 2.4 m and stays flat to 7 m
    meshOuter: 5.0, meshSkirt: 0.35, liftBand: [1.0, 2.4], shelf: 7,
    // [from, to, bias, reach]: positive bias plants forest beside that stretch, negative clears it
    forest: [
      [['tertre_rouge1', 0, 'end'], ['mulsanne', -150, 'start'], 0.75, 420],       // pine forest along the long straight
      [['mulsanne', 120, 'end'], 9600, 0.6, 380],             // woods along the Étangs road
      [['indianapolis', 0, 'end'], 11300, 0.3, 300],          // copses toward the Entrée des Courbes
      [['raccordement2', 0, 'end'], ['passerelle_chicane1', 0, 'start'], -0.9, 330],             // stadium section stays open
      [['esses1', 0, 'start'], ['tertre_rouge1', 0, 'end'], -0.3, 220],         // heath by the Esses
      [['courbes1', 0, 'start'], ['raccord_chicane1', 0, 'start'], -0.25, 200],     // open fields inside the last sector
    ],
    // fields with hedgerows elsewhere; planted trees stay within `reach` m of the barriers (canopy painted beyond)
    fields: { size: 210, hedge: 0.55 },
    trees: { reach: 330, species: 'country', fieldEdges: [[2400, 7560], [7800, 9050], [10100, 10800]] },
    snowLine: 9000, treeLine: 9000,
    // where no trees grow: the paddock laid out in the start/finish frame (a along the track, l across, + = left), the
    // surveyed grandstands and the view from them, the buildings and the spectator banks. The ground is the survey's.
    sites: [
      { name: 'paddock', track: true, a0: -150, a1: 300, l0: -86, l1: -9 },
      { name: 'grandstands', grandstands: GRANDSTANDS },
      ...ST.buildings.map((g) => ({ name: g.name, footprint: g.pts })),
      ...ST.banks.map((g) => ({ name: g.name, bank: g })),
    ],
  },

  // ---- venue (see src/world/trackside/trackside.js)
  venue: {
    stadium: { start: -740, end: 1720, signals: [[-442,0],[-133,0],[94,1],[302,0],[556,0],[795,1],[1184,0]] },
    // the paddock's extent; the pit lane and its markings follow their own route in sarthe_circuit.bin
    pits: { lane: [-113,393], storeys: 2, paddock: 88 },
    // the surveyed footbridges (the first one carries the game's wordmark); the Passerelle after the Dunlop chicane
    // (OSM w256129642) is the Dunlop bridge, a tyre-shaped arch
    bridges: SARTHE_OVERHEAD.bridges.map((b, i) => [b.s, i === 0 ? 'wordmark' : 'circuit', b.kind]),
    // the surveyed overhead portals (gantries over the public roads and the circuit), on posts behind the barriers
    gantries: SARTHE_OVERHEAD.gantries.map((g) => [g.s, g.clear]),
    // grandstands (see GRANDSTANDS above); the long straight and the roads to the slow corners have none. Buildings
    // stand on their surveyed footprints.
    grandstands: GRANDSTANDS,
    footprintBuildings: ST.buildings,
    // floodlights only at the pits, the chicanes and the slow corners; headlamps light the rest
    lit: [['passerelle_chicane1', 1], ['passerelle_chicane2', 0], ['premiere_chicane1', 0], ['premiere_chicane2', 1], ['premiere_chicane3', 0], ['deuxieme_chicane1', 1], ['deuxieme_chicane2', 0], ['deuxieme_chicane3', 1],
      ['mulsanne', 0], ['indianapolis', 1], ['arnage', 0], ['raccord_chicane1', 1], ['raccord_chicane2', 0], ['raccordement1', 1], ['raccordement2', 0]],
    paddockMasts: { from: -140, to: 230, step: 92, side: 1, gap: 78, height: 30 },
    delineators: 24,
    marshal: { every: 330 },
    boards: ['passerelle_chicane1', 'premiere_chicane1', 'deuxieme_chicane1', 'mulsanne', 'indianapolis', 'arnage', 'raccord_chicane1'],
    houses: [
      [['mulsanne', 0, 'start'], [[-60, 70, 0.2, 12, 9, 6.0], [-10, 92, -0.1, 14, 9, 6.4], [40, 84, 0.3, 10, 8, 5.6], [-110, 60, 0.0, 11, 8, 5.8]]],
      [['arnage', 0, 'start'], [[-70, 58, 0.25, 12, 9, 6.0], [-20, 74, -0.2, 11, 8, 5.6], [40, 64, 0.1, 13, 9, 6.2]]],
      [2310, [[0, -36, 0.0, 14, 10, 6.4], [30, -40, 0.1, 10, 8, 5.4]]],
      [6850, [[0, 34, 0.05, 16, 10, 7.0], [40, 38, -0.1, 11, 8, 5.6]]],
    ],
    houseStyle: 'farm',
  },

  signs: {
    banner: 'CIRCUIT DE LA SARTHE',
    wordmark: 'ALPENGLOW  ·  CIRCUIT DE LA SARTHE',
    // local boards in place of the alpine ones (invented names)
    brands: {
      0: ['SARTHE', '#101a30', '#ff6a45', 800, 125], 13: ['PINÈDE', '#24402c', '#f1e2b0', 800, 125],
      14: ['RELAIS 9', '#c2261e', '#fff4ea', 900, 87], 15: ['LA SARTHE', '#f2efe8', '#101a30', 600, 75],
    },
  },
};

export { SARTHE };
