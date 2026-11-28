// The SPW air survey records both sides of the GP circuit, including lateral changes of material.
// Approximate barrier hardware and venue dressing follow the existing procedural trackside system.
import { SPA_GEOMETRY, SPA_TURNS, SPA_SECTIONS_Z, SPA_BAND_STEP } from './spa_layout.js';
import { SPA_HEIGHTS } from './spa_terrain.js';
import { SPA_PROFILE } from './spa_profile.js';

const zone = (side, from, to, barrier) => ({ side, from, to, barrier, runoff: 'grass', width: 6 });
const SPA = {
  id: 'spa', name: 'Circuit de Spa-Francorchamps', shortName: 'Spa-Francorchamps',
  blurb: 'The 7.004 km Ardennes circuit. Climb through Eau Rouge and Raidillon, then descend through Bruxelles and Pouhon.',
  laps: 2, officialLength: 7004, setup: 'qualifying',
  credits: ['Layout © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
    'Procedural road, kerbs and barriers. Cross-section measurements checked against Fenryr’s Spa-Francorchamps 2025 v1.1 GP reference. youtube.com/watch?v=qXlaGNqrE4Y',
    'Runoff interpreted from SPW Orthophotos 2026, 7 April, with the July FIA T5 update. Terrain from SPW MNT 2021–2022. Woodland from the ULiège / SPW forest mask.'],
  layout: { ...SPA_GEOMETRY, datum: 350, exactHeading: true, elevInterp: 'linear', elevSmooth: 0, elevPasses: 0 }, surveyProfile: SPA_PROFILE,
  halfWidth: 6, widths: [], crossSectionsZ: SPA_SECTIONS_Z, bandStep: SPA_BAND_STEP,
  zoneDefault: { runoff: 'grass', width: 6, barrier: 'armco' },
  zones: [
    zone('R',6950,315,'pitwall'), zone('L',6930,375,'wallFence'),
    zone('L',388,620,'tires'), zone('R',455,1040,'wallFence'),
    zone('L',1100,1445,'tires'), zone('R',1260,1510,'tires'), zone('L',1470,1570,'wallFence'),
    zone('L',2390,2830,'tires'), zone('R',2390,2700,'tires'),
    zone('L',2990,3210,'tires'), zone('R',3260,3430,'tires'),
    zone('R',3810,4420,'tires'), zone('L',4400,4470,'wallFence'), zone('L',4470,4620,'tires'),
    zone('R',4600,4820,'tires'), zone('L',4930,5760,'tires'), zone('R',5830,6460,'tires'),
    zone('L',6700,6910,'tires'), zone('R',6800,6960,'tires'),
  ],
  // FIA distances of 2,254 and 5,074 m along the 3D centreline, converted to horizontal game stations.
  sectors: [2250.49,5067.16], speedTrap: 1315, formationDistance: 410,
  // FIA Belgian GP 2026, document 7 v4. Markings projected onto the game's horizontal centreline.
  straightModeZones: [
    { start: 4, lowGripStart: 58, end: 308 }, // A1, pit straight
    { start: 550, lowGripStart: 605, end: 907 }, // A2, La Source to Eau Rouge
    { start: 1359, lowGripStart: 1667, end: 2373 }, // A3, Kemmel
    { start: 5344, lowGripStart: 5396, end: 5701 }, // A4, Paul Frère to T16
    { start: 6297, lowGripStart: 6326, end: 6664 }, // A5, Blanchimont to Bus Stop
  ],
  overtakeDetection: 6800, // OTD / Safety Car Line 1
  env: { kind: 'country', lake: null, heightfield: SPA_HEIGHTS, terrain: { center: [240,830], farSize: 24576, farRes: 2048, nearSize: 3840, nearRes: 1920, forestRes: 1024, leafSize: 48, levels: 10 },
    forest: [[1400,2370,.75,380],[3100,4460,.6,340],[4820,6600,.7,410],[6800,1350,-.9,250]],
    trees: { reach: 300, species: 'country' }, fields: { size: 220, hedge: .15 }, snowLine: 9000, treeLine: 9000,
    sites: [{ name: 'GP paddock', track: true, a0: -153, a1: 285, l0: -88, l1: -11, blend: 10 }] },
  // SPW spring orthophoto. Lap timing uses the control stripe at station zero.
  startGrid: { start: 122.6, poleBar: 112.3, rowGap: 16, poleSide: 1, gantry: 146 },
  venue: { pits: { a0: -145, a1: 245, lane: [-153,285] }, followGrade: true,
    bridges: [[830,'circuit']], stands: [[65,0,4,195,14],[760,0,6,140,10],[1270,0,6,190,16]],
    lit: [[SPA_TURNS[0],0],[SPA_TURNS[2],0],[SPA_TURNS[4],0],[SPA_TURNS[17],0]],
    paddockMasts: { from: -135, to: 245, step: 90, side: 1, gap: 72, height: 30 },
    marshal: { from: 240, every: 360 }, boards: [0,4,7,9,11,13,17].map(i=>SPA_TURNS[i]), houses: [] },
  signs: {
    banner: 'SPA-FRANCORCHAMPS', wordmark: 'ALPENGLOW  ·  SPA-FRANCORCHAMPS',
    brands: {
      0: ['ARDENNES', '#101a30', '#ff6a45', 800, 125], 13: ['FRANCOR', '#24402c', '#f1e2b0', 800, 125],
      14: ['EAU ROUGE', '#c2261e', '#fff4ea', 900, 87], 15: ['SPA-FRANCORCHAMPS', '#f2efe8', '#101a30', 600, 75],
    },
  },
};

export { SPA };
