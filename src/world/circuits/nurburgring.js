// Nürburgring: the Nordschleife (20.8 km, from T13) and the 24h layout (25.4 km, the GP circuit's Variante into the
// Nordschleife), both from one function. The road, kerbs, run-off and barriers come from the survey
// (nordschleife_survey.js / nurburgring24h_survey.js, tools/survey/nurburgring_export.py); the ground and woodland
// from the RLP LiDAR (nurburgring_terrain.js); the structures over the track from the survey (<layout>_overhead.js).
// Every lap position of the previous hand layout is moved onto the surveyed laps by
// tools/survey/nurburgring_module_remap.py (nurburgring_remap.js). Station 0: the thin line on the T13 straight
// (Nordschleife), the chequered control/finish band on the GP straight (24h; the thin line at the front of the grid,
// ~238 m on, is the start line). Buildings, boards and advertising are invented. Plain data only; see index.js.
import { NORDSCHLEIFE_GEOMETRY, NORDSCHLEIFE_SECTIONS, NORDSCHLEIFE_BAND_STEP, NORDSCHLEIFE_KERBS, NORDSCHLEIFE_ZONES } from './nordschleife_survey.js';
import { N24_GEOMETRY, N24_SECTIONS, N24_BAND_STEP, N24_KERBS, N24_ZONES } from './nurburgring24h_survey.js';
import { NURBURGRING_HEIGHTS } from './nurburgring_terrain.js';
import { NORDSCHLEIFE_OVERHEAD } from './nordschleife_overhead.js';
import { N24_OVERHEAD } from './nurburgring24h_overhead.js';
import { NORDSCHLEIFE_REMAP, N24_REMAP } from './nurburgring_remap.js';

const zone = (side, from, to, barrier, step) => ({ side, from, to, barrier, step: step === 'step', runoff: 'grass', width: 6 });
// Nordschleife grid behind the start gantry at signed lap station g (Le Mans spacing: line 3 m before the gantry, pole
// bar 10.3 m behind the line); cars right of centre first, 1.85 m out (the T13 road is ~8 m wide there)
const nsGrid = (g) => ({ start: g - 3, poleBar: g - 13.3, rowGap: 16, poleSide: -1, lateral: 1.85, gantry: g });

function nurburgring(S, combined) {
  const { R, O } = S;
  const name = combined ? 'Nürburgring 24h' : 'Nürburgring Nordschleife';
  // the GP pit lane (24h only): the previous layout's garages and lane, remapped (a pit-lane survey will refine them)
  // Surveyed (anchors/nurburgring24h_pitlane.json, 2025 LiDAR + 2023 DOP): garage fronts (no ground returns under the
  // roof edge) e 18.2-20.0 beyond the right white line from lap ~-13 to 295, i.e. 26.3 m from the centreline at the
  // line; lane lines (lap stations of the chequered-band lap; e from the right white line): one along the pit-wall side,
  // the pair between the fast and working lanes, the garage-side line. a0/a1/lane still come from the remap of the old
  // layout; the survey says garages a0 -13 .. a1 295 and lane [-126, 341] (pit-entry split at lap 25232 = -126, exit
  // opening ends at 341): set them in nurburgring_module_remap.py when the remap is re-run on this lap.
  const pits = R.pits ? { ...R.pits, ...(combined ? { front: 26.3, marks: [
    { from: -60, to: 323, e: 4.0, w: 0.15, col: 'white' }, { from: -13, to: 295, e: 7.5, w: 0.15, col: 'white' },
    { from: -13, to: 295, e: 9.1, w: 0.15, col: 'white' }, { from: -13, to: 295, e: 10.1, w: 0.15, col: 'white' },
    { from: -13, to: 295, e: 17.0, w: 0.15, col: 'white' }] } : {}) } : null;
  return {
    id: combined ? 'nurburgring24h' : 'nordschleife', name, shortName: combined ? 'Nürburgring 24h' : 'Nordschleife',
    blurb: combined ? 'The 25.378 km endurance layout, from the Grand Prix grid into the Nordschleife.' :
      'The full 20.832 km Nordschleife, from T13 through the Karussell and back over Döttinger Höhe.',
    credits: [
      'Track edges, kerbs, run-off and barriers surveyed from the GeoBasis-RLP LiDAR (2025) and DOP20 orthophotos (2023); kerbs checked against race onboard footage and street-level imagery.',
      'Road surface, terrain and woodland from GeoBasis-RLP DGM1 / DOM1 (2025). ©GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]',
      'Search guide © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
    ],
    laps: 1, officialLength: combined ? 25378 : 20832,

    layout: { ...S.geometry, datum: 280 },          // world y = surveyed height - 280 m
    surveyProfile: { asset: S.profile },
    halfWidth: combined ? 6 : 4, widths: [], crossSectionsAsset: S.sections, bandStep: S.bandStep,
    // Nürburgring kerbs are red and white throughout (anchors/nurburgring_kerb_evidence.json: 135 of 136 red/white,
    // one Karussell concrete band with none)
    kerbScheme: 'redWhite', kerbSchemes: S.kerbs,
    zoneDefault: { runoff: 'grass', width: 6, barrier: 'armco' },
    // first trackside barrier per side and its kind, from the hand-annotated anchors (nurburgring_export.py)
    zones: S.zones.map(([side, from, to, barrier, step]) => zone(side, from, to, barrier, step)),

    sectors: R.sectors, formationDistance: combined ? 470 : 250,
    // Döttinger Höhe (and, 24h, the GP pit straight), the previous layout's zones remapped
    straightModeZones: R.straightModeZones,
    // 24h: start = the thin line at the front of the GP grid; the start gantry where the survey puts it.
    // Nordschleife (no painted grid there): the grid stands behind the real T13 start gantry (39.5 m before station 0),
    // laid out as at Le Mans: start line 3 m before the gantry, pole bar 10.3 m behind the line. With 20 slots 8 m
    // apart the back rows stand in the Hohenrain chicane (owner's choice, 2026-12-10).
    startGrid: combined
      ? { ...R.startGrid, rowGap: 16, poleSide: 1, gantry: O.start ?? R.startGrid.gantry }
      : nsGrid(O.start - R.length),

    env: {
      kind: 'country', lake: null,
      heightfield: { ...NURBURGRING_HEIGHTS, offset: R.offset },   // the lap's station 0 in the survey frame (C0)
      terrain: { center: R.terrainCenter, farSize: 24576, farRes: 2048, nearSize: 8448, nearRes: 2112, forestRes: 1536, leafSize: 48, levels: 10 },
      meshOuter: 7, meshSkirt: .5, liftBand: [1.2, 3.4], shelf: 9,
      forest: R.forest,
      trees: { reach: 235, species: 'country' }, fields: { size: 240, hedge: .15 }, snowLine: 9000, treeLine: 9000,
      sites: R.paddock ? [{ name: 'GP paddock', track: true, a0: R.paddock[0], a1: R.paddock[1], l0: -85, l1: -9, blend: 12 }] : [],
    },
    venue: {
      pits, followGrade: true,
      // the surveyed footbridges and overhead portals (the first footbridge carries the wordmark)
      bridges: O.bridges.map((b, i) => [b.s, i === 0 ? 'wordmark' : 'circuit', b.kind]),
      gantries: O.gantries.map((g) => [g.s, g.clear]),
      stands: R.stands,
      lit: [], paddockMasts: { from: R.masts[0], to: R.masts[1], step: 100, side: 1, gap: 40, height: 22 },
      marshal: { from: R.marshal, every: 580 }, boards: [], houses: [],
    },
    signs: {
      banner: name.toUpperCase(), wordmark: 'ALPENGLOW  ·  ' + name.toUpperCase(),
      brands: {
        0: ['EIFEL', '#101a30', '#ff6a45', 800, 125], 13: ['RINGWERK', '#24402c', '#f1e2b0', 800, 125],
        14: ['KARUSSELL', '#c2261e', '#fff4ea', 900, 87], 15: ['NÜRBURGRING', '#f2efe8', '#101a30', 600, 75],
      },
    },
  };
}

const NORDSCHLEIFE = nurburgring({ R: NORDSCHLEIFE_REMAP, O: NORDSCHLEIFE_OVERHEAD, geometry: NORDSCHLEIFE_GEOMETRY, profile: 'nordschleife_profile.bin',
  sections: NORDSCHLEIFE_SECTIONS, bandStep: NORDSCHLEIFE_BAND_STEP, kerbs: NORDSCHLEIFE_KERBS, zones: NORDSCHLEIFE_ZONES }, false);
const NURBURGRING_24H = nurburgring({ R: N24_REMAP, O: N24_OVERHEAD, geometry: N24_GEOMETRY, profile: 'nurburgring24h_profile.bin',
  sections: N24_SECTIONS, bandStep: N24_BAND_STEP, kerbs: N24_KERBS, zones: N24_ZONES }, true);

export { NORDSCHLEIFE, NURBURGRING_24H };
