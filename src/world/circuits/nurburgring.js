// The forest road is surveyed once. Each variant carries its own
// start and finish, pit network and measured joins at T13.
import { NURBURGRING_HEIGHTS } from './nurburgring_terrain.js';
import { NORDSCHLEIFE_OVERHEAD } from './nordschleife_overhead.js';
import { N24_OVERHEAD } from './nurburgring24h_overhead.js';

// Nordschleife grid behind the start gantry at signed lap station g (Le Mans spacing: line 3 m before the gantry, pole
// bar 10.3 m behind the line); cars right of centre first, 1.85 m out (the T13 road is ~8 m wide there)
const nsGrid = (g) => ({ start: g - 3, poleBar: g - 13.3, rowGap: 16, poleSide: -1, lateral: 1.85, laneEnd: 12, gantry: g });

function nurburgring(combined) {
  const O = combined ? N24_OVERHEAD : NORDSCHLEIFE_OVERHEAD;
  const name = combined ? 'Nürburgring 24h' : 'Nürburgring Nordschleife';
  const pits = combined ? { a0: -13, a1: 295, lane: [-126,341], front: 26.3, roofStand: false, tower: 'round' } : null;
  return {
    id: combined ? 'nurburgring24h' : 'nordschleife', name, shortName: combined ? 'Nürburgring 24h' : 'Nordschleife',
    blurb: combined ? 'The 25.378 km endurance layout, from the Grand Prix grid into the Nordschleife.' :
      'The full 20.832 km Nordschleife, from T13 through the Karussell and back over Döttinger Höhe.',
    credits: [
      'Road geometry, kerbs, run-off and barriers reconstructed from GeoBasis-RLP LiDAR and 2023 DOP20 orthophotos with onboard video checks.',
      'Terrain and woodland from GeoBasis-RLP DGM1 / DOM1 (2025). ©GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]',
      'Search guide © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
    ],
    laps: 1, officialLength: combined ? 25378 : 20832,

    kerbScheme: 'redWhite',
    // Three gameplay sectors and deployment zones. The real timing
    // system on the 24h course has additional intermediate loops.
    sectors: combined ? [8393.1,16938.1] : [6793.8,13994.6],
    formationDistance: combined ? 470 : 250,
    straightModeZones: combined
      ? [{ start: 22202, end: 23867 }, { start: 25240, end: 380 }]
      : [{ start: 17942, end: 19607 }],
    // GP grid ahead of the finish stripe. T13 has no painted grid,
    // so place boxes behind its starting gantry, 39.5 m before zero.
    startGrid: combined
      ? { start: 238.2, poleBar: 228.2, rowGap: 16, poleSide: 1, gantry: O.start }
      : nsGrid(-39.5),

    env: {
      kind: 'country', lake: null,
      heightfield: { ...NURBURGRING_HEIGHTS },
      terrain: { center: combined ? [1073,-1878] : [853,-2369], farSize: 24576, farRes: 2048, nearSize: 8448, nearRes: 2112, forestRes: 1536, leafSize: 48, levels: 10 },
      meshOuter: 7, meshSkirt: .5, liftBand: [1.2, 3.4], shelf: 9,
      forest: combined ? [[4424,25177,.8,450],[25337,3994,-.8,300]] : [[248,20512,.8,450]],
      trees: { reach: 235, species: 'country', clearing: combined ? [-532,295,151] : null },
      fields: { size: 240, hedge: .15 }, snowLine: 9000, treeLine: 9000,
      sites: combined ? [{ name: 'GP paddock', track: true, a0: -126, a1: 341, l0: -85, l1: -9, blend: 12 }] : [],
    },
    venue: {
      pits, followGrade: true,
      stadium: combined ? { start: -332, end: 4280,
        signals: [[-155,1],[109,0],[291,1],[436,0],[965,0],[1404,1],[2096,0],[2790,1],[3440,0],[3980,0]] } : null,
      // the surveyed footbridges and overhead portals (the first footbridge carries the wordmark)
      bridges: O.bridges.map((b, i) => [b.s, i === 0 ? 'wordmark' : 'circuit', b.kind]),
      gantries: O.gantries.map((g) => [g.s, g.clear]),
      // DOP20. Main tier after the footbridge, then a separate rake
      // overlooking the hairpin, on the bearing at station 485.
      stands: combined ? [[278,0,14,316,'main'],[485,0,14,176,'medium',104]] : [[-3,0,4,55,7]],
      lit: [], paddockMasts: { from: combined ? -13 : -3, to: combined ? 295 : -3, step: 100, side: 1, gap: 40, height: 22 },
      delineators: 32,
      marshal: { from: combined ? 460 : 217, every: 580 }, boards: [], houses: [],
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

const NORDSCHLEIFE = nurburgring(false);
const NURBURGRING_24H = nurburgring(true);

export { NORDSCHLEIFE, NURBURGRING_24H };
