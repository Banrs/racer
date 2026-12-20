// Circuit de la Sarthe: a long, fast circuit (13.6 km, clockwise), largely on closed public roads through pine
// woods and fields, with two chicanes on the Hunaudières straight. The road, kerbs, run-off and barriers come from the
// survey (sarthe_survey.js, tools/survey/sarthe_export.py; on the public roads the race edge is the painted rive line
// and the paved shoulder beyond it is run-off); the ground from IGN LiDAR HD (sarthe_terrain.js). Corner names are
// the traditional place names (brand-named corners renamed); buildings, boards and advertising are invented. Plain data
// only; see src/world/circuits/index.js for the format.
import { SARTHE_SURVEY_GEOMETRY, SARTHE_SURVEY_SECTIONS, SARTHE_SURVEY_BAND_STEP, SARTHE_SURVEY_KERBS, SARTHE_SURVEY_ZONES } from './sarthe_survey.js';
import { SARTHE_HEIGHTS } from './sarthe_terrain.js';
import { SARTHE_STRUCTURES } from './sarthe_structures.js';
import { SARTHE_OVERHEAD } from './sarthe_overhead.js';

const ST = SARTHE_STRUCTURES;
// Grandstands (src/world/trackside/grandstands.js) where the mapped stands are: one main grandstand along the whole pit
// straight into the first curve, opposite the pits, with a deeper roof section over the line carrying the main
// screen; the pit-side and corner stands as separate, smaller buildings in the same language. s: lap positions of the
// ends, or from: the mapped stands whose lap extent it takes; the distance from the track follows the mapped stands (fit: 'const' keeps it parallel to the track) unless dF
// is given. One object for the terrain platforms and the structures, so both read the same (cached) plan.
const GRANDSTANDS = {
  stands: ST.stands, margin: 6,
  buildings: [
    { name: 'Main grandstand', kind: 'main', side: 0, s: [-56, 634], dF: 27, feature: [-22, 24] },
    { name: 'Tribune 23', kind: 'medium', side: 0, s: [-296, -222] },             // follows the mapped stand, whose far corner meets the barrier; ends within the remap's ~2 m
    { name: 'Pit-side stand', kind: 'medium', side: 1, from: ['Tribune'], fit: 'const' },
    { name: 'Tribune 9', kind: 'corner', side: 0, from: ['Tribune 9'] },
    { name: 'Tribune 8', kind: 'terrace', side: 0, from: ['Tribune 8 (Panorama)'], fit: 'const' },
    { name: 'Tribunes 4 to 7', kind: 'corner', side: 0, from: ['Tribune 7', 'Tribune 6', 'Tribune 5', 'Tribune 4'] },
    { name: 'Tribune 3', kind: 'terrace', side: 0, from: ['Tribune 3 (La Chapelle)'], fit: 'const' },
    { name: 'Tribune 1', kind: 'terrace', side: 0, from: ['Tribune 1 (Tertre Rouge)'], fit: 'const' },
  ],
};
const zone = (side, from, to, barrier, step) => ({ side, from, to, barrier, step: step === 'step', runoff: 'grass', width: 6 });

const SARTHE = {
  id: 'sarthe',
  name: 'Circuit de la Sarthe',
  shortName: 'La Sarthe',
  blurb: '13.6 km of closed country roads through pine woods and fields, two chicanes on the Hunaudières straight.',
  laps: 1,
  officialLength: 13626,
  credits: [
    'Track edges, kerbs, run-off and barriers surveyed from IGN BD ORTHO® orthophotos 2025, 2022 and 2019; kerbs checked against race onboard footage and race-week photos.',
    'Road surface, terrain and woodland from IGN LiDAR HD (January 2024 survey). IGN data: Licence Ouverte / Etalab 2.0.',
    'Search guide and structure footprints © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
  ],

  layout: { ...SARTHE_SURVEY_GEOMETRY, datum: 40 },          // world y = surveyed height - 40 m
  surveyProfile: { asset: 'sarthe_profile.bin' },
  halfWidth: 6.0, widths: [], crossSectionsAsset: SARTHE_SURVEY_SECTIONS, bandStep: SARTHE_SURVEY_BAND_STEP,
  // Le Mans (ACO) kerbs are yellow and blue
  kerbScheme: 'yellowBlue', kerbSchemes: SARTHE_SURVEY_KERBS,
  zoneDefault: { runoff: 'grass', width: 6, barrier: 'armco' },
  // first trackside barrier per side and its kind, from the hand-annotated anchors (tools/survey/sarthe_export.py)
  zones: SARTHE_SURVEY_ZONES.map(([side, from, to, barrier, step]) => zone(side, from, to, barrier, step)),

  straightModeZones: [
    // the previous layout's zones, moved onto the surveyed lap (tools/survey/remap_circuit.py)
    { start: 2732.1, end: 3842.1 }, { start: 4333.1, end: 5813.2 }, { start: 6574.2, end: 7459.2 }, // Hunaudières
    { start: 7819.2, end: 8349.2 }, { start: 8589.2, end: 8904.2 }, // Mulsanne to Indianapolis
    { start: 10226.3, end: 10551.3 }, // Arnage exit
  ],
  sectors: [['hunaudieres_b', 0, 'start'], ['golf4', 0, 'end']],
  formationDistance: 560,
  // the start gantry where the LiDAR shows it (sarthe_overhead.js)
  startGrid: { start: 0, poleBar: -10.3, rowGap: 16, poleSide: 1, gantry: SARTHE_OVERHEAD.start ?? 3 },

  // ---- world
  env: {
    kind: 'country',
    // FAR 2048^2 over 24.576 km (12 m texels). NEAR 2592^2 over 6.912 km (2.67 m texels, 18 per 48 m quadtree leaf,
    // aligned to the leaf grid): the whole 2.7 x 5.4 km loop plus the 7 % blend margin; the road mesh carries the
    // corridor out to 3 m behind the barriers, so the near map only has to meet it there. Forest mask 2048^2 (3.4 m)
    // so hedgerows survive.
    heightfield: { ...SARTHE_HEIGHTS, offset: [0.023, -0.001] },   // the lap's control-line point in the survey frame
    terrain: { center: [1354, 1359], farSize: 24576, farRes: 2048, nearSize: 6912, nearRes: 2592, forestRes: 2048, leafSize: 48, levels: 10 },
    lake: null,
    // the coarser near map meets the corridor mesh further out: the mesh reaches 5 m behind the barrier and dips
    // 0.35 m at its edge into the terrain, which ducks under it only up to 2.4 m and stays flat to 7 m
    meshOuter: 5.0, meshSkirt: 0.35, liftBand: [1.0, 2.4], shelf: 7,
    // [from, to, bias, reach]: positive bias plants forest beside that stretch, negative clears it
    forest: [
      [['tertre_rouge4', 0, 'start'], ['mulsanne', -150, 'start'], 0.75, 420],       // pine forest along the long straight
      [['mulsanne', 120, 'end'], ['indy_entry', 0, 'end'], 0.6, 380],             // woods along the Étangs road
      [['indianapolis', 0, 'end'], ['courbes_link', 0, 'end'], 0.3, 300],          // copses toward the Entrée des Courbes
      [['raccordement2', 0, 'end'], ['passerelle_chicane1', 0, 'start'], -0.9, 330],             // stadium section stays open
      [['esses1', 0, 'start'], ['tertre_rouge1', 0, 'end'], -0.3, 220],         // heath by the Esses
      [['courbes1', 0, 'start'], ['raccord_chicane1', 0, 'start'], -0.25, 200],     // open fields inside the last sector
    ],
    // fields with hedgerows elsewhere; planted trees stay within `reach` m of the barriers (canopy painted beyond)
    fields: { size: 210, hedge: 0.55 },
    trees: { reach: 330, species: 'country', fieldEdges: [[2400, 7560], [7800, 9050], [10100, 10800]] },
    snowLine: 9000, treeLine: 9000,
    // building sites: the paddock laid out in the start/finish frame (a along the track, l across, + = left), then
    // level platforms shaped like each surveyed grandstand and building, and mounds raised under the spectator banks
    sites: [
      { name: 'paddock', track: true, a0: -150, a1: 300, l0: -86, l1: -9, blend: 16 },
      { name: 'grandstands', grandstands: GRANDSTANDS, blend: 6 },
      ...ST.buildings.map((g) => ({ name: g.name, footprint: g.pts, blend: 5 })),
      ...ST.banks.map((g) => ({ name: g.name, bank: g, raise: 2.6, blend: 9 })),
    ],
  },

  // ---- venue (see src/world/trackside/trackside.js)
  venue: {
    // pit lane surveyed (anchors/sarthe_pitlane.json): garage block (LiDAR facade at e 15.0 from the right white line, centre-line
    // offset 7.3 + 15.0) from lap 13615 (-9) to 285; the lane runs from the pit wall's start (13511, -113) to its end (393).
    // Lane lines (lap stations; e from the right white line, 2025 orthophoto): white, one along the pit-wall side (5.4), the pair
    // between the fast and working lanes (8.9, 10.0) and the outer line (13.9)
    pits: { a0: -9, a1: 285, lane: [-113, 393], front: 22.3, marks: [
      { from: -64, to: 360, e: 5.4, w: 0.15, col: 'white' }, { from: -64, to: 360, e: 8.9, w: 0.15, col: 'white' },
      { from: -64, to: 360, e: 10.0, w: 0.15, col: 'white' }, { from: -30, to: 285, e: 13.9, w: 0.15, col: 'white' }] },
    pitWing: true,                       // the pit building under a wing roof like the grandstand's (trackside.js)
    followGrade: true,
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
    marshal: { from: 180, every: 330 },
    boards: ['passerelle_chicane1', 'premiere_chicane1', 'deuxieme_chicane1', 'mulsanne', 'indianapolis', 'arnage', 'raccord_chicane1'],
    houses: [
      [['mulsanne', 0, 'start'], [[-60, 70, 0.2, 12, 9, 6.0], [-10, 92, -0.1, 14, 9, 6.4], [40, 84, 0.3, 10, 8, 5.6], [-110, 60, 0.0, 11, 8, 5.8]]],
      [['arnage', 0, 'start'], [[-70, 58, 0.25, 12, 9, 6.0], [-20, 74, -0.2, 11, 8, 5.6], [40, 64, 0.1, 13, 9, 6.2]]],
      [['hunaudieres_b', 300, 'start'], [[0, -36, 0.0, 14, 10, 6.4], [30, -40, 0.1, 10, 8, 5.4]]],
      [['hunaudieres_c3', 400, 'start'], [[0, 34, 0.05, 16, 10, 7.0], [40, 38, -0.1, 11, 8, 5.6]]],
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
