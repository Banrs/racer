// Circuit de la Sarthe: a long, fast circuit (13.6 km, clockwise), largely on closed public roads through pine
// woods and fields, with two chicanes on the Hunaudières straight. The layout and elevation come from a survey
// (see sarthe_layout.js); everything here is authored dressing. Corner names are
// the traditional place names (brand-named corners renamed); buildings, boards and advertising
// are invented. Plain data only; see src/world/circuits/index.js for the format.
import { SARTHE_LAYOUT } from './sarthe_layout.js';
import { SARTHE_STRUCTURES } from './sarthe_structures.js';

const L = SARTHE_LAYOUT, ST = SARTHE_STRUCTURES;
// Grandstands (src/world/trackside/grandstands.js) where the mapped stands are: one main grandstand along the whole pit
// straight into the first curve, opposite the pits, with a deeper roof section over the line carrying the main
// screen; the pit-side and corner stands as separate, smaller buildings in the same language. s: lap positions of the
// ends, or from: the mapped stands whose lap extent it takes; the distance from the track follows the mapped stands (fit: 'const' keeps it parallel to the track) unless dF
// is given. One object for the terrain platforms and the structures, so both read the same (cached) plan.
const GRANDSTANDS = {
  stands: ST.stands, margin: 6,
  buildings: [
    { name: 'Main grandstand', kind: 'main', side: 0, s: [-56, 632], dF: 27, feature: [-22, 24] },
    { name: 'Tribune 23', kind: 'medium', side: 0, s: [-296, -222], fit: 'const' },
    { name: 'Pit-side stand', kind: 'medium', side: 1, from: ['Tribune'], fit: 'const' },
    { name: 'Tribune 9', kind: 'corner', side: 0, from: ['Tribune 9'] },
    { name: 'Tribune 8', kind: 'terrace', side: 0, from: ['Tribune 8 (Panorama)'], fit: 'const' },
    { name: 'Tribunes 4 to 7', kind: 'corner', side: 0, from: ['Tribune 7', 'Tribune 6', 'Tribune 5', 'Tribune 4'] },
    { name: 'Tribune 3', kind: 'terrace', side: 0, from: ['Tribune 3 (La Chapelle)'], fit: 'const' },
    { name: 'Tribune 1', kind: 'terrace', side: 0, from: ['Tribune 1 (Tertre Rouge)'], fit: 'const' },
  ],
};
const shoulder = (side, from, to) => ({ side, from, to, runoff: 'grass', width: 3.5, barrier: 'armco' });

const SARTHE = {
  id: 'sarthe',
  name: 'Circuit de la Sarthe',
  shortName: 'La Sarthe',
  blurb: '13.6 km of closed country roads through pine woods and fields, two chicanes on the Hunaudières straight.',
  laps: 1,
  credits: [
    'Track layout derived from OpenStreetMap data © OpenStreetMap contributors, available under the Open Database Licence (ODbL 1.0): openstreetmap.org/copyright',
    'Elevation: IGN – RGE ALTI®, 2026 (Licence Ouverte / Etalab 2.0)',
  ],

  layout: {
    startHeadingDeg: L.startHeadingDeg, closeWith: L.closeWith, segments: L.segments, elev: L.elev,
    // survey profile: linear between points, then a 30 m box filter run three times so crests stay under ~0.4 g
    elevInterp: 'linear', elevSmooth: 30, elevPasses: 3, closeIterations: 10,
    datum: 40,                                   // world y = surveyed height - 40 m
  },

  halfWidth: 6.0,
  widths: [
    [['raccordement2', 25, 'end'], ['pit_straight', 0, 'end'], 6.5],                    // pit straight
    [['hunaudieres_a', 0, 'start'], ['premiere_chicane1', -40, 'start'], 5.75],               // the long straight: public road
    [['premiere_chicane3', 40, 'end'], ['deuxieme_chicane1', -40, 'start'], 5.75],
    [['deuxieme_chicane3', 40, 'end'], ['mulsanne', -40, 'start'], 5.75],
    [['golf1', 30, 'start'], ['indy_entry', -30, 'start'], 5.75],
    [['arnage_straight', 40, 'start'], ['courbes_link', 0, 'end'], 5.75],
  ],

  // Unlisted stretches: grass verge and a steel barrier close to the road.
  zoneDefault: { runoff: 'grass', width: 4.6, barrier: 'armco' },
  zones: [
    // Pit straight: pit wall on the right (pit lane beyond), spectator wall and debris fence on the left.
    { side: 'R', from: ['raccordement2', 30, 'end'], to: ['pit_straight', -10, 'end'], runoff: 'asphalt', width: 2.6, barrier: 'pitwall' },
    { side: 'L', from: ['raccordement2', 22, 'end'], to: ['pit_straight', 0, 'end'], runoff: 'grass', width: 4.2, barrier: 'wallFence' },
    // Courbe de la Passerelle (fast right, uphill): painted run-off outside.
    { side: 'L', from: ['pit_straight', 0, 'end'], to: ['passerelle_approach', 0, 'start'], runoff: 'asphalt', width: 13, barrier: 'tires' },
    { side: 'R', from: ['pit_straight', -10, 'end'], to: ['passerelle_approach', 20, 'start'], runoff: 'grass', width: 6, barrier: 'armco' },
    // Chicane de la Passerelle (left, right).
    { side: 'L', from: ['passerelle_approach', 0, 'start'], to: ['passerelle_chicane1', 6, 'start'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'R', from: ['passerelle_approach', 20, 'start'], to: ['passerelle_chicane_link', 0, 'end'], runoff: 'gravel', width: 22, barrier: 'tires' },
    { side: 'L', from: ['passerelle_chicane1', 6, 'start'], to: ['passerelle_bridge1', 40, 'start'], runoff: 'gravel', width: 17, barrier: 'tires' },
    { side: 'R', from: ['passerelle_chicane_link', 0, 'end'], to: ['passerelle_bridge1', 30, 'start'], runoff: 'grass', width: 6, barrier: 'armco' },
    // Under the footbridge, then La Chapelle (downhill right).
    { side: 'R', from: ['passerelle_bend', -10, 'start'], to: ['passerelle_bridge2', 0, 'end'], runoff: 'grass', width: 8, barrier: 'armco' },
    { side: 'L', from: ['la_chapelle', 10, 'start'], to: ['esses_link1', 10, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    // Esses de la Forêt (left, right, right).
    { side: 'R', from: ['esses_link1', -30, 'end'], to: ['esses1', 25, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    { side: 'L', from: ['esses1', 0, 'end'], to: ['esses2', 30, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    { side: 'L', from: ['esses3', 0, 'start'], to: ['esses3', 20, 'end'], runoff: 'grass', width: 8, barrier: 'armco' },
    // Tertre Rouge (right, then the long double apex onto the straight).
    { side: 'L', from: ['tertre_rouge_link1', -20, 'end'], to: ['tertre_rouge1', 30, 'end'], runoff: 'gravel', width: 24, barrier: 'tires' },
    { side: 'L', from: ['tertre_rouge1', 30, 'end'], to: ['tertre_rouge4', 0, 'end'], runoff: 'asphalt', width: 9, barrier: 'armco' },
    // Ligne Droite des Hunaudières: a narrow grass verge and guardrails on the public road.
    shoulder('L', ['tertre_rouge4', 0, 'end'], ['hunaudieres_b', -150, 'end']),
    shoulder('R', ['tertre_rouge4', 0, 'end'], ['hunaudieres_b', -60, 'end']),
    // Première Chicane (right, left, right): escape road straight on.
    { side: 'L', from: ['hunaudieres_b', -150, 'end'], to: ['premiere_chicane1', 0, 'end'], runoff: 'asphalt', width: 26, barrier: 'tires' },
    { side: 'R', from: ['hunaudieres_b', -60, 'end'], to: ['premiere_chicane1', 0, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'R', from: ['premiere_chicane1', 0, 'end'], to: ['premiere_chicane_link', 0, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    { side: 'L', from: ['premiere_chicane1', 0, 'end'], to: ['premiere_chicane2', -10, 'end'], runoff: 'grass', width: 8, barrier: 'armco' },
    { side: 'L', from: ['premiere_chicane2', -10, 'end'], to: ['premiere_chicane3', 30, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'R', from: ['premiere_chicane_link', 0, 'end'], to: ['premiere_chicane3', 30, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    shoulder('L', ['premiere_chicane3', 30, 'end'], ['hunaudieres_c3', -60, 'end']),
    shoulder('R', ['premiere_chicane3', 30, 'end'], ['hunaudieres_c3', -150, 'end']),
    // Deuxième Chicane (left, right, left).
    { side: 'R', from: ['hunaudieres_c3', -150, 'end'], to: ['deuxieme_chicane1', 0, 'end'], runoff: 'asphalt', width: 26, barrier: 'tires' },
    { side: 'L', from: ['hunaudieres_c3', -60, 'end'], to: ['deuxieme_chicane1', 0, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'L', from: ['deuxieme_chicane1', 0, 'end'], to: ['deuxieme_chicane_link2', 0, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    { side: 'R', from: ['deuxieme_chicane1', 0, 'end'], to: ['deuxieme_chicane2', -10, 'end'], runoff: 'grass', width: 7, barrier: 'armco' },
    { side: 'R', from: ['deuxieme_chicane2', -10, 'end'], to: ['deuxieme_chicane3', 30, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'L', from: ['deuxieme_chicane_link2', 0, 'end'], to: ['deuxieme_chicane3', 30, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    shoulder('L', ['deuxieme_chicane3', 30, 'end'], ['mulsanne_kink2', 0, 'start']),
    shoulder('R', ['deuxieme_chicane3', 30, 'end'], ['mulsanne', -40, 'start']),
    { side: 'L', from: ['mulsanne_kink2', 0, 'start'], to: ['mulsanne_link', 0, 'start'], runoff: 'grass', width: 8, barrier: 'armco' },
    // Virage de Mulsanne (hard braking, right).
    { side: 'L', from: ['mulsanne_link', 0, 'start'], to: ['mulsanne', 25, 'end'], runoff: 'gravel', width: 30, barrier: 'tires' },
    { side: 'R', from: ['mulsanne', -40, 'start'], to: ['mulsanne', 15, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    // Route du Golf: the wooded public road.
    shoulder('L', ['mulsanne', 25, 'end'], ['indy_entry', 0, 'start']),
    shoulder('R', ['mulsanne', 15, 'end'], ['indy_entry', 0, 'end']),
    // Courbe du Golf into Indianapolis (left, downhill).
    { side: 'L', from: ['indy_entry', 0, 'start'], to: ['indianapolis', 5, 'start'], runoff: 'grass', width: 10, barrier: 'armco' },
    { side: 'R', from: ['indy_entry', 0, 'end'], to: ['indianapolis', 20, 'end'], runoff: 'gravel', width: 22, barrier: 'tires' },
    { side: 'L', from: ['indianapolis', 5, 'start'], to: ['indianapolis', 10, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    // Arnage (slowest corner, right).
    { side: 'L', from: ['indy_arnage', 60, 'start'], to: ['arnage', 25, 'end'], runoff: 'gravel', width: 26, barrier: 'tires' },
    { side: 'R', from: ['indy_arnage', 120, 'start'], to: ['arnage', 15, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    // Courbe du Buisson: the road between the fields.
    shoulder('L', ['arnage', 25, 'end'], ['courbes_link', 0, 'end']),
    shoulder('R', ['arnage', 15, 'end'], ['courbes_link', 0, 'end']),
    // Entrée des Courbes, Virage du Pont, Virage du Karting: fast, barriers close.
    { side: 'L', from: ['courbes1', 0, 'start'], to: ['courbes2', 10, 'end'], runoff: 'asphalt', width: 5, barrier: 'wallFence' },
    { side: 'R', from: ['courbes1', 0, 'start'], to: ['courbes2', 10, 'end'], runoff: 'grass', width: 4.4, barrier: 'armco' },
    { side: 'R', from: ['pont_link1', 0, 'start'], to: ['pont2', 10, 'end'], runoff: 'asphalt', width: 6.5, barrier: 'wallFence' },
    { side: 'L', from: ['pont_link1', 0, 'start'], to: ['pont2', 10, 'end'], runoff: 'grass', width: 5, barrier: 'armco' },
    { side: 'L', from: ['karting_link', 0, 'start'], to: ['karting2', 15, 'end'], runoff: 'gravel', width: 17, barrier: 'tires' },
    { side: 'R', from: ['karting_link', 0, 'start'], to: ['karting2', 15, 'end'], runoff: 'grass', width: 5, barrier: 'armco' },
    { side: 'R', from: ['karting_left_link1', 0, 'start'], to: ['karting_left', 15, 'end'], runoff: 'asphalt', width: 8, barrier: 'wallFence' },
    { side: 'L', from: ['karting_left_link1', 0, 'start'], to: ['karting_left', 15, 'end'], runoff: 'grass', width: 5, barrier: 'armco' },
    // Maison Blanche and the straight to the last chicanes.
    { side: 'L', from: ['maison_blanche1', 0, 'start'], to: ['mb_straight', 0, 'end'], runoff: 'asphalt', width: 5, barrier: 'wallFence' },
    { side: 'R', from: ['maison_blanche1', 0, 'start'], to: ['mb_straight', -20, 'end'], runoff: 'asphalt', width: 5, barrier: 'wallFence' },
    // Chicane du Raccordement (left, right) and the Raccordement (left, tight right) onto the pit straight.
    { side: 'R', from: ['mb_straight', -20, 'end'], to: ['raccord_chicane1', 0, 'end'], runoff: 'gravel', width: 20, barrier: 'tires' },
    { side: 'L', from: ['mb_straight', 0, 'end'], to: ['raccord_chicane1', 0, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'L', from: ['raccord_chicane1', 0, 'end'], to: ['raccord_chicane_link', 0, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'R', from: ['raccord_chicane1', 0, 'end'], to: ['raccord_chicane_link', 0, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'R', from: ['raccord_chicane_link', 0, 'end'], to: ['raccordement1', 0, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'L', from: ['raccord_chicane_link', 0, 'end'], to: ['raccordement1', 0, 'end'], runoff: 'grass', width: 6, barrier: 'armco' },
    { side: 'L', from: ['raccordement1', 0, 'end'], to: ['raccordement2', 22, 'end'], runoff: 'gravel', width: 16, barrier: 'tires' },
    { side: 'R', from: ['raccordement1', 0, 'end'], to: ['raccordement2', 30, 'end'], runoff: 'grass', width: 5, barrier: 'armco' },
  ],

  // continuous kerbs on both sides through the two chicanes on the long straight
  kerbs: [
    { side: 'L', from: ['premiere_chicane1', -10, 'start'], to: ['premiere_chicane3', -30, 'end'] }, { side: 'R', from: ['premiere_chicane1', -10, 'start'], to: ['premiere_chicane3', -30, 'end'] },
    { side: 'L', from: ['deuxieme_chicane1', -10, 'start'], to: ['deuxieme_chicane3', -30, 'end'] }, { side: 'R', from: ['deuxieme_chicane1', -10, 'start'], to: ['deuxieme_chicane3', -30, 'end'] },
  ],

  straightModeZones: [
    { start: 2730, end: 3840 }, { start: 4330, end: 5810 }, { start: 6570, end: 7455 }, // Hunaudières
    { start: 7810, end: 8340 }, { start: 8580, end: 8895 }, // Mulsanne to Indianapolis
    { start: 10215, end: 10540 }, // Arnage exit
  ],
  overtakeDetection: 2600,
  sectors: [['hunaudieres_b', 0, 'start'], ['golf4', 0, 'end']],
  speedTrap: ['deuxieme_chicane1', -120, 'start'],
  formationDistance: 560,
  startGrid: { start: 0, poleBar: -10.3, rowGap: 16, poleSide: 1, gantry: 3 },

  // ---- world
  env: {
    kind: 'country',
    // FAR 2048^2 over 24.576 km (12 m texels). NEAR 2592^2 over 6.912 km (2.67 m texels, 18 per 48 m quadtree leaf,
    // aligned to the leaf grid): the whole 2.7 x 5.4 km loop plus the 7 % blend margin; the road mesh carries the
    // corridor out to 3 m behind the barriers, so the near map only has to meet it there. Forest mask 2048^2 (3.4 m)
    // so hedgerows survive.
    terrain: { center: [1350, 1360], farSize: 24576, farRes: 2048, nearSize: 6912, nearRes: 2592, forestRes: 2048, leafSize: 48, levels: 10 },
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
    trees: { reach: 330, species: 'country' },
    snowLine: 9000, treeLine: 9000,
    // building sites: the paddock laid out in the start/finish frame (a along the track, l across, + = left), then
    // level platforms shaped like each surveyed grandstand and building, and mounds raised under the spectator banks
    sites: [
      { name: 'paddock', track: true, a0: -150, a1: 236, l0: -86, l1: -9, blend: 16 },
      { name: 'grandstands', grandstands: GRANDSTANDS, blend: 6 },
      ...ST.buildings.map((g) => ({ name: g.name, footprint: g.pts, blend: 5 })),
      ...ST.banks.map((g) => ({ name: g.name, bank: g, raise: 2.6, blend: 9 })),
    ],
  },

  // ---- venue (see src/world/trackside/trackside.js)
  venue: {
    pits: { a0: -110, a1: 170, lane: [-150, 236] },
    pitWing: true,                       // the pit building under a wing roof like the grandstand's (trackside.js)
    followGrade: true,
    // the surveyed footbridges (the first one carries the game's wordmark)
    bridges: ST.bridges.map((b, i) => [{ at: b.at }, i === 0 ? 'wordmark' : 'circuit']),
    // grandstands (see GRANDSTANDS above); the long straight and the roads to the slow corners have none. Buildings
    // stand on their surveyed footprints.
    grandstands: GRANDSTANDS,
    footprintBuildings: ST.buildings,
    // floodlights only at the pits, the chicanes and the slow corners; headlamps light the rest
    lit: [['passerelle_chicane1', 1], ['passerelle_chicane2', 0], ['premiere_chicane1', 0], ['premiere_chicane2', 1], ['premiere_chicane3', 0], ['deuxieme_chicane1', 1], ['deuxieme_chicane2', 0], ['deuxieme_chicane3', 1],
      ['mulsanne', 0], ['indianapolis', 1], ['arnage', 0], ['raccord_chicane1', 1], ['raccord_chicane2', 0], ['raccordement1', 1], ['raccordement2', 0]],
    paddockMasts: { from: -140, to: 230, step: 92, side: 1, gap: 78, height: 30 },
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
