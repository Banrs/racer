// A flat rounded triangle for the physics benches: three equal straights (300 m, or `straight`) and three 120-degree corners of radius R, 24 m of
// asphalt either side of the centreline, no elevation. Registered as circuit id `skidpad-R` (tools only).
import { CIRCUITS } from '../src/world/circuits/index.js';
import { getTrack } from '../src/world/track/track.js';

export function skidpad(R, straight = 300) {
  const id = `skidpad-${R}` + (straight === 300 ? '' : `-${straight}`);
  if (!CIRCUITS.some((c) => c.id === id)) {
    CIRCUITS.push({
      id, name: id, shortName: id, laps: 1, credits: [],
      layout: {
        startHeadingDeg: 0, closeWith: ['b', 'c'],
        segments: [{ id: 'a', s: straight }, { id: 'c1', r: R, a: -120, ease: 0 }, { id: 'b', s: straight }, { id: 'c2', r: R, a: -120, ease: 0 },
          { id: 'c', s: straight }, { id: 'c3', r: R, a: -120, ease: 0 }],
        elev: [['a', 0, 0], ['c3', 1, 0]], elevInterp: 'smooth', elevSmooth: 1, datum: 0,
      },
      halfWidth: 24, widths: [],
      zoneDefault: { runoff: 'asphalt', width: 30, barrier: 'tires' }, zones: [],
      sectors: [['c1', 0, 'start'], ['b', 0, 'start']], speedTrap: ['a', 100, 'start'], formationDistance: 300,
      startGrid: { start: 0, poleBar: -10, rowGap: 16, poleSide: 1, gantry: 3 },
      env: { kind: 'alpine' },
    });
  }
  return getTrack(id);
}
