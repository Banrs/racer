// The working garages under the pit buildings, one bay after another along a front that need not be straight: at(a) is the
// frame of the front a metres along it (its first pier at l = 27, away from the lane), its floor at h = 0.
import { SM } from '../../render/static.js';
import { UP, DOWN, GeomBuilder, hash, lin, pt } from '../geom.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { SIGNS } from './signs.js';
import { TEAMS } from '../../game/teams.js';
import { crewLod, garageCrew } from './crew.js';
import { pitBuilding } from './pitbuilding.js';

const WHITE = [1, 1, 1], GRAPHITE = [0.03, 0.033, 0.038], STEEL = [0.36, 0.37, 0.39], PIER = [0.74, 0.745, 0.75], DOOR = [0.115, 0.12, 0.13], LAMP = [1.0, 0.96, 0.9];

// Bays of width bw from a0 on: a pier with the team's colour on its foot and the car's number on a fin, and a door, most of
// them rolled up on a lit bay with the team's cabinets, screens and tyres in it. first: the first door's team, shut: the
// share of doors that are down.
function garageBays(scene, B, lights, at, a0, bays, bw, { first = 0, shut = 0.22 } = {}) {
  let crew;
  for (let k = 0; k < bays; k++) {
    if (k % 4 === 0) crew = new GeomBuilder(8800, 42000); // four fully staffed bays
    const team = ((k >> 1) + first) % TEAMS.length, F = at(a0 + k * bw), toTrack = [-F.lx, 0, -F.lz], right = [-F.tx, 0, -F.tz];
    const tc = lin(TEAMS[team].primary).map((v) => v * 0.7 + 0.02);    // paint, not light: a little duller than the livery
    const wall = (a, c, l, h0, h1, mat, col, uv) => B.strip(F, a, c, l, h0, l, h1, mat, col, toTrack, uv);
    B.box(F, -0.45, 0.45, 27, 28, 0, 4.4, SM.CLAD, PIER);
    B.occ = 0.3;                                               // inside a bay: sky through the door only (a floor for the tiers without traced sky occlusion)
    B.box(F, -0.08, 0.08, 28, 34, 0, 4.4, SM.PAINT, [0.3, 0.3, 0.3], 'bn');
    B.occ = 0;
    numberFin(crew, F, tc, 2 * team + k % 2);
    B.box(F, -0.45, 0.45, 26.975, 27.4, 0.2, 1.8, SM.PAINT, tc, 'bf');
    for (const edge of [0.5, bw - 0.5]) B.box(F, edge - 0.05, edge + 0.05, 27.08, 27.49, 0, 4.38, SM.GALV, STEEL, 'btf');
    const floors = scene.bays ??= [[bw, []]];
    let layer = 0;
    if (hash(k + 17 * first) < shut) wall(0.45, bw - 0.45, 27.6, 0, 4.4, SM.SHUTTER, DOOR);
    else {
      const blockers = [[2.125, 33.48, 0.375, 0.375, 0.91], [bw - 1.85, 33.42, 0.42, 0.42, 0.61]];
      garageCrew(crew, F, 0, bw, team, k, blockers);
      layer = floors.push([bw, blockers]) - 1;
      // (the team's name, the timing bank and the ceiling's work lights show through the open door from across the track)
      B.sign(pt(F, bw * 0.5, 33.82, 3.42), right, 5.15, 0.74, SIGNS.team(team), WHITE, SM.SIGN, toTrack);
      for (const [n, a] of [[0, 1.1], [1, 2.38]]) wall(a, a + 1.16, 32.98, 1.31, 2.02, SM.SCREEN, [((k * 7 + n * 3) % 31) / 255, (k + n) % 4 / 255, 0], [1, 1, 0, 0]);
      B.box(F, 0.28, 0.45, 28.12, 32.3, 2.54, 2.96, SM.PAINT, tc, 'n');
      B.occ = 0.3;
      wall(0.45, bw - 0.45, 27.6, 3.85, 4.4, SM.SHUTTER, DOOR);
      wall(0, bw, 34, 0, 4.4, SM.CLAD, [0.4, 0.4, 0.4]);
      wall(0.6, bw - 0.6, 33.9, 3.0, 3.9, SM.PAINT, tc);
      for (const l of [29.6, 32.2]) B.strip(F, 1.2, bw - 1.2, l, 4.37, l + 0.25, 4.37, SM.LAMP, LAMP, DOWN, [3200, 1, 3200, 1]);
      B.box(F, bw - 2.8, bw - 0.9, 33.0, 33.85, 0, 1.9, SM.DRAWERS, GRAPHITE, 'b');
      B.box(F, 0.9, 3.35, 33.1, 33.85, 0, 1.05, SM.DRAWERS, tc, 'bt');
      B.box(F, 0.84, 3.41, 33.0, 33.85, 1.05, 1.12, SM.GALV, STEEL);
      wall(1.05, 3.59, 33.01, 1.27, 2.06, SM.PAINT, GRAPHITE);
      wall(bw - 2.82, bw - 0.9, 32.98, 1.7, 1.92, SM.PAINT, tc);
      for (const a of [0.87, bw - 0.87]) B.box(F, a - 0.025, a + 0.025, 28.94, 29, 3.42, 4.4, SM.GALV, STEEL, 'bt');
      B.box(F, bw - 0.9, bw - 0.3, 28.6, 30.4, 0, 1.5, SM.PAINT, [0.07, 0.07, 0.075], 'b');
      B.box(F, 0.6, bw - 0.6, 28.9, 29.02, 3.18, 3.42, SM.PAINT, tc, '');
      B.occ = 0;
      // the light of the bay's strips, on its floor, walls and cabinets and spilling out of the door; a working garage
      // keeps them on all day, so they are not dimmed with the floodlights (lights.js always)
      lights.push({ pos: pt(F, bw * 0.5, 30.8, 4.15), at: pt(F, bw * 0.5, 30.2, 0), color: [1.0, 0.96, 0.9], cd: 12000, range: 12, outer: 84, inner: 40, radius: 1.2, always: true });
    }
    B.occ = 0.35;
    B.strip(F, 0, bw, 28, 4.4, 34, 4.4, SM.PAINT, [0.2, 0.2, 0.21], DOWN);
    B.occ = 0.25;
    B.strip(F, 0, bw, 26, 0.035, 34, 0.035, SM.BAY, [layer / 255, bw / 10, 0], UP, [-bw * 0.5, 26, bw * 0.5, 34]);
    B.occ = 0;
    if (k % 4 === 3 || k + 1 === bays) scene.add(crew.mb, false, 'pit-crew', crewLod(crew, 118));
  }
  B.box(at(a0 + bays * bw), -0.45, 0.45, 27, 28, 0, 4.4, SM.CLAD, PIER);
}

// The number of the car behind a door, on a slim fin that stands out from the pier: read on the way in.
function numberFin(B, F, tc, car) {
  const fin = [[27.02, 2.62], [26.2, 2.78], [26.12, 3.0], [26.12, 4.3], [27.02, 4.3]], X = (u, [l, h]) => pt(F, u, l, h);
  for (const sg of [-1, 1]) for (let i = 1; i + 1 < fin.length; i++) B.tri(X(sg * 0.045, fin[0]), X(sg * 0.045, fin[i]), X(sg * 0.045, fin[i + 1]), SM.PAINT, GRAPHITE, [F.tx * sg, 0, F.tz * sg]);
  for (let i = 0; i + 1 < fin.length; i++) B.strip(F, -0.045, 0.045, ...fin[i], ...fin[i + 1], SM.PAINT, i === 2 ? tc : GRAPHITE, [-F.lx, i < 2 ? -1 : 0.01, -F.lz]);
  B.sign(pt(F, -0.05, 26.57, 3.62), [F.lx, 0, F.lz], 0.72, 0.72, SIGNS.car(car), WHITE, SM.SIGN, [-F.tx, 0, -F.tz]);
}

// Spa's old pits on the downhill straight, the endurance races' second pit lane: two shallower buildings of the same kind
// as the one on the start straight, either side of the access crossing. They stand on the surveyed wall `row` (they are
// the barrier there), follow its line and its grade door by door, and keep within the real buildings' depth.
function enduranceBoxes(scene, lights, id, row, upper, display) {
  const B = new GeomBuilder(), glass = new GeomBuilder(), L = row.at(-1).along - row[0].along;
  const where = (a) => {                                     // the wall's own line there, straight on past its ends
    let i = 0; while (i + 2 < row.length && row[i + 1].along - row[0].along < a) i++;
    const p = row[i], q = row[i + 1], u = (a - (p.along - row[0].along)) / (q.along - p.along);
    return [p.x + (q.x - p.x) * u, p.y + (q.y - p.y) * u, p.z + (q.z - p.z) * u];
  };
  const bays = Math.round(L / 6.8), bw = L / bays, away = [-row[0].lx, -row[0].lz];
  const at = (a) => {
    const p = where(a - bw / 2), q = where(a + bw / 2), c = where(a), d = Math.hypot(q[0] - p[0], q[2] - p[2]), tx = (q[0] - p[0]) / d, tz = (q[2] - p[2]) / d, sg = tz * away[0] - tx * away[1] > 0 ? 1 : -1;
    return { x: c[0] - 27 * sg * tz, y: c[1] + 0.17, z: c[2] + 27 * sg * tx, tx, tz, lx: sg * tz, lz: -sg * tx, gy: (q[1] - p[1]) / d };
  };
  const first = upper ? 3 : 7, back = upper ? 40.4 : 37.6;
  garageBays(scene, B, lights, at, 0, bays, bw, { first, shut: 0.45 });
  pitBuilding(B, glass, at(L / 2), 0, L, bays, { id, tower: false, storeys: 1, display, at, back, nose: 22.8, foot: -2.2, first });
  for (let a = 0; a <= L; a += 8) { const [x, , z] = pt(at(a), 0, (27 + back) / 2, 0); addKeepOut(x, z, 9.5); }
  scene.add(B.mb, true, 'endurance-boxes');
  scene.add(glass.mb, false, 'endurance-glass', null, true);
}

export { garageBays, enduranceBoxes };
