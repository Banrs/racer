// Additional venue details for the SPW survey. The game loads the road,
// its timing origin and named bends from spa_circuit.bin.
import { SPA_HEIGHTS } from './spa_terrain.js';

const SPA = {
  id: 'spa', name: 'Circuit de Spa-Francorchamps', shortName: 'Spa-Francorchamps',
  laps: 2, officialLength: 7004,
  credits: ['Track edges, kerbs and run-off from SPW (Service public de Wallonie) orthophotos 2024 and 2026 with onboard video checks.',
    'Road surface, camber and terrain from the SPW 2021–22 LiDAR-derived MNT and MNS. Woodland from the ULiège / SPW forest mask.',
    'Search guide © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright'],
  kerbScheme: 'redYellow',
  // FIA distances of 2,254 and 5,074 m along the 3D centreline, converted to horizontal game stations.
  sectors: [2250.50,5067.16], formationDistance: 410, flyingDistance: 1330,
  // FIA Belgian GP 2026, document 7 v4. Markings projected onto the game's horizontal centreline.
  straightModeZones: [
    { start: 4, lowGripStart: 58, end: 308 }, // A1, pit straight
    { start: 545, lowGripStart: 600, end: 902 }, // A2, La Source to Eau Rouge
    { start: 1354, lowGripStart: 1662, end: 2368 }, // A3, Kemmel
    { start: 5343, lowGripStart: 5395, end: 5701 }, // A4, Paul Frère to T16
    { start: 6297, lowGripStart: 6326, end: 6664 }, // A5, Blanchimont to Bus Stop
  ],
  env: { kind: 'country', lake: null, heightfield: SPA_HEIGHTS, terrain: { center: [240,830], farSize: 24576, farRes: 2048, nearSize: 3840, nearRes: 1920, forestRes: 1024, leafSize: 48, levels: 10 },
    forest: [[1400,2370,.75,380],[3100,4460,.6,340],[4820,6600,.7,410],[6800,1350,-.9,250]],
    trees: { reach: 300, species: 'upland' }, fields: { size: 220, hedge: .15 }, snowLine: 9000, treeLine: 9000,
    sites: [{ name: 'GP paddock', track: true, a0: -16, a1: 271, l0: -77, l1: -23.9 }] },
  // Painted lines in the SPW 2024 orthophoto (control stripe at station zero, start line, grid marks every 8 m).
  startGrid: { start: 122.15, poleBar: 111.7, rowGap: 16, poleSide: 1, gantry: 145 },
  venue: { pits: { lane: [-28,321], tower: false, storeys: 2 },
    stadium: { start: -482, end: 1540, signals: [[-309,0],[-106,0],[105,1],[307,0],[568,0],[850,1],[1218,0],[1470,1]] },
    // only the real footbridges: spans in the 2021-22 LiDAR surface model and the 2024 and 2026 orthophotos,
    // seen crossing the track in the 2026 GP pole-lap onboard (not 4820, a thin gantry; not 830, absent at the GP)
    bridges: [[3579,'wordmark','classic'],[4391,'circuit','classic'],[6547,'circuit','modern']],
    // the pit straight's, the old pit straight's (it ends short of the footbridge's landing) and the Raidillon's
    stands: [[92,0,12,216,20],[750,0,5,140,16],[1282,0,6,150,22]],
    // Shown with the setting Future buildings (track.showPlanned). Two stands the organisers roofed or built in 2026, out in
    // the woods: the fan zone's on the paved field outside Les Combes, and the one outside the exit of Double Gauche. And the
    // hotel and hospitality house planned at the foot of Eau Rouge, where the circuit's old one stands (opening 2028).
    planned: {
      stands: [[2806,0,6,124,16,0,true],[4232,1,5,116,14,0,true]],
      lodge: { s: [1038, 1124], side: 1, from: 33, depth: 22 },
    },
    lit: [['T1',0],['T3',0],['T5',0],['T18',0]],
    paddockMasts: { from: -135, to: 245, step: 90, side: 1, gap: 72, height: 30 },
    marshal: { every: 360 }, boards: ['T1','T5','T8','T10','T12','T14','T18'], houses: [] },
  signs: {
    banner: 'SPA-FRANCORCHAMPS', wordmark: 'ALPENGLOW  ·  SPA-FRANCORCHAMPS',
    brands: {
      0: ['ARDENNES', '#101a30', '#ff6a45', 800, 125], 13: ['FRANCOR', '#24402c', '#f1e2b0', 800, 125],
      14: ['EAU ROUGE', '#c2261e', '#fff4ea', 900, 87], 15: ['SPA-FRANCORCHAMPS', '#f2efe8', '#101a30', 600, 75],
    },
  },
};

export { SPA };
