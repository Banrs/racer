// The SPW air survey records both sides of the GP circuit, including lateral changes of material.
// Approximate barrier hardware and venue dressing follow the existing procedural trackside system.
import { SPA_GEOMETRY, SPA_TURNS, SPA_SECTIONS, SPA_BAND_STEP, SPA_KERBS, SPA_ZONES } from './spa_layout.js';
import { SPA_HEIGHTS } from './spa_terrain.js';
import { SPA_PROFILE } from './spa_profile.js';

const zone = (side, from, to, barrier, step) => ({ side, from, to, barrier, step: step === 'step', runoff: 'grass', width: 6 });
const SPA = {
  id: 'spa', name: 'Circuit de Spa-Francorchamps', shortName: 'Spa-Francorchamps',
  blurb: 'The 7.004 km Ardennes circuit. Climb through Eau Rouge and Raidillon, then descend through Bruxelles and Pouhon.',
  laps: 2, officialLength: 7004,
  credits: ['Track edges, kerbs and runoff surveyed from SPW (Service public de Wallonie) orthophotos 2024, 2025 and 2026; kerbs checked against F1 onboard footage.',
    'Road surface and camber from SPW LiDAR MNT 2021–2022, cross-checked against MNT 2013–2014. Terrain from SPW MNT 2021–2022. Woodland from the ULiège / SPW forest mask.',
    'Search guide © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright'],
  layout: { ...SPA_GEOMETRY, datum: 350 }, surveyProfile: SPA_PROFILE,
  halfWidth: 6, widths: [], crossSectionsAsset: SPA_SECTIONS, bandStep: SPA_BAND_STEP, kerbSchemes: SPA_KERBS,
  zoneDefault: { runoff: 'grass', width: 6, barrier: 'armco' },
  // first trackside barrier per side and its kind, from the hand-annotated anchors (tools/survey/spa_export.py)
  zones: SPA_ZONES.map(([side, from, to, barrier, step]) => zone(side, from, to, barrier, step)),
  // FIA distances of 2,254 and 5,074 m along the 3D centreline, converted to horizontal game stations.
  sectors: [2250.50,5067.17], formationDistance: 410,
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
    trees: { reach: 300, species: 'country' }, fields: { size: 220, hedge: .15 }, snowLine: 9000, treeLine: 9000,
    sites: [{ name: 'GP paddock', track: true, a0: -153, a1: 285, l0: -88, l1: -11, blend: 10 }] },
  // Painted lines in the SPW 2024 orthophoto (control stripe at station zero, start line, grid marks every 8 m).
  startGrid: { start: 122.15, poleBar: 111.7, rowGap: 16, poleSide: 1, gantry: 145 },
  venue: { pits: { a0: -145, a1: 245, lane: [-153,285],
    // garage doors ~16.5 m beyond the right white line on the 2024 orthophoto (LiDAR roofs from 13-15.5 m). Lane lines
    // (lap stations; e from the right white line) as on the 2026 orthophoto and the FIA's 2026 pit-lane photo (Race
    // Director's notes): white, one along the pit-wall side and the pair between the fast and working lanes (red in 2024)
    front: 23.9, marks: [{ from: -20, to: 278, e: 5.6, w: 0.15, col: 'white' }, { from: -20, to: 278, e: 9.4, w: 0.25, col: 'white' },
      { from: -18, to: 278, e: 10.3, w: 0.15, col: 'white' }] }, followGrade: true,
    // only the real footbridges: spans in the 2021-22 LiDAR surface model and the 2024 and 2026 orthophotos,
    // seen crossing the track in the 2026 GP pole-lap onboard (not 4820, a thin gantry; not 830, absent at the GP)
    bridges: [[3579,'wordmark'],[4391,'circuit'],[6547,'circuit']], stands: [[65,0,4,195,14],[755,0,6,140,10],[1265,0,6,190,16]],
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
