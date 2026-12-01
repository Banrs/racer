import { NORDSCHLEIFE_LAYOUT, N24_LAYOUT, EIFEL_HEIGHTS } from './nurburgring_layout.js';

function nurburgring(layout, combined) {
  const name = combined ? 'Nürburgring 24h' : 'Nürburgring Nordschleife';
  const lengths = new Map(layout.segments.map(g => [g.id, g.s ?? Math.abs(g.a) * Math.PI/180 * g.r + g.ease]));
  const ref = ([id, fraction]) => [id, lengths.get(id) * fraction, 'start'];
  const widths = layout.widths.flatMap((p,i,all) =>
    p[2] === null ? [] : [[ref(p), ref(all[(i+1)%all.length]), p[2]]]);
  const zone = (side, from, to, runoff, width, barrier) => ({ side, from, to, runoff, width, barrier });
  const pits = combined ? { a0: -150, a1: 180, lane: [-190,225] } : null;
  const nsOffset = combined ? 4016 : 0;
  const sectors = combined ? [8150,16700] : [6800,14000]; // game timing splits
  return {
    id: combined ? 'nurburgring24h' : 'nordschleife', name, shortName: combined ? 'Nürburgring 24h' : 'Nordschleife',
    blurb: combined ? 'The 25.378 km endurance layout, from the Grand Prix grid into the Nordschleife.' :
      'The full 20.832 km Nordschleife, from T13 through the Karussell and back over Döttinger Höhe.',
    credits: ['Layout and tagged road widths © OpenStreetMap contributors, ODbL 1.0 · openstreetmap.org/copyright',
      '©GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]'],
    laps: 1, officialLength: combined ? 25378 : 20832,
    layout: { ...layout, datum: 280, exactHeading: true }, halfWidth: combined ? 6 : 4, widths,
    zoneDefault: { runoff: 'grass', width: 3.6, barrier: 'armco' },
    zones: [
      ...(combined ? [zone('R',25200,300,'asphalt',2.8,'pitwall'),zone('L',25180,390,'asphalt',6,'wallFence'),
        zone('L',390,530,'asphalt',23,'tires'),zone('R',3730,3870,'asphalt',17,'tires')] : []),
      // (after the asphalt run-off: zones apply in order, so the surveyed gravel beds win where they overlap)
      ...layout.gravel.map(([side,a,b,width])=>zone(side,a,b,'gravel',width,'tires')),
      // Outside of Flugplatz and Aremberg, measured approximately on LVermGeoRP DOP20.
      zone('L',nsOffset+2340,nsOffset+2505,'grass',9,'armco'),
      zone('L',nsOffset+3875,nsOffset+3910,'gravel',11,'tires'),
      zone('L',nsOffset+3910,nsOffset+3990,'gravel',21,'tires'),
      zone('L',nsOffset+3990,nsOffset+4040,'gravel',13,'tires'),
    ],
    sectors, speedTrap: combined ? 23400 : 19400, formationDistance: combined ? 470 : 250,
    straightModeZones: combined
      ? [
          { start: 3420, lowGripStart: 3465, end: 3570 }, // GP back straight to NGK chicane
          { start: 14045, lowGripStart: null, end: 14450 }, // Kesselchen uphill (dry only)
          { start: 21845, lowGripStart: 21975, end: 23640, lowGripEnd: 23540 }, // Döttinger Höhe, before Antoniusbuche
          { start: 25005, lowGripStart: 25045, end: 120 }, // GP pit straight
        ]
      : [
          { start: 10025, lowGripStart: null, end: 10440 }, // Kesselchen uphill (dry only)
          { start: 17830, lowGripStart: 17960, end: 19625, lowGripEnd: 19525 }, // Döttinger Höhe, before Antoniusbuche
        ],
    overtakeDetection: combined ? 21880 : 17865,
    startGrid: combined
      ? { start: 0, poleBar: -10.3, rowGap: 16, poleSide: 1, gantry: 3 }
      : { start: 152.3, poleBar: 142, rowGap: 16, poleSide: -1, lateral: 1.85, gantry: 156 },
    env: { kind: 'country', lake: null, heightfield: { ...EIFEL_HEIGHTS, offset: layout.offset },
      terrain: { center: combined ? [1240,-2050] : [850,-2370], farSize: 24576, farRes: 2048, nearSize: 8448, nearRes: 2112, forestRes: 1536, leafSize: 48, levels: 10 },
      meshOuter: 7, meshSkirt: .5, liftBand: [1.2,3.4], shelf: 9,
      forest: combined ? [[4180,24940,.8,450],[25100,3750,-.8,300]] : [[250,20520,.8,450]],
      trees: { reach: 235, species: 'country' }, fields: { size: 240, hedge: .15 }, snowLine: 9000, treeLine: 9000,
      sites: pits ? [{ name: 'GP paddock', track: true, a0: -190, a1: 225, l0: -85, l1: -9, blend: 12 }] : [] },
    venue: { pits, followGrade: true, bridges: [], stands: combined ? [[30,0,6,215,14]] : [[0,0,4,55,7]],
      lit: [], paddockMasts: { from: 0, to: combined ? 200 : 0, step: 100, side: 1, gap: 40, height: 22 },
      marshal: { from: 220, every: 580 }, boards: [], houses: [] },
    signs: {
      banner: name.toUpperCase(), wordmark: 'ALPENGLOW  ·  ' + name.toUpperCase(),
      brands: {
        0: ['EIFEL', '#101a30', '#ff6a45', 800, 125], 13: ['RINGWERK', '#24402c', '#f1e2b0', 800, 125],
        14: ['KARUSSELL', '#c2261e', '#fff4ea', 900, 87], 15: ['NÜRBURGRING', '#f2efe8', '#101a30', 600, 75],
      },
    },
  };
}
const NORDSCHLEIFE = nurburgring(NORDSCHLEIFE_LAYOUT, false);
const NURBURGRING_24H = nurburgring(N24_LAYOUT, true);

export { NORDSCHLEIFE, NURBURGRING_24H };
