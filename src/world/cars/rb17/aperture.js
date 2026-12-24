// The inside of the canopy: the moulding under its skins, and the frame round each door opening with its ledge and its seal (015, 016).
import { ZONE } from '../../carslot.js';
import { columns, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { LINING, mirrored } from './canopy.js';
import { DOOR_EDGE, INNER_DOOR, INNER_REAR, INNER_SHELL, WINDOW_CLEAR } from './canopyLines.js';
import { skin, under } from './canopySkin.js';
import { lipDepth, throughLining } from './handleRecess.js';
import { inset, panel, subtract, thin } from './outline.js';
import { greenhouseEdge } from './package.js';

// The door is bevelled on the inside along the screen pillar, where its corner swings past the frame. Metres.
const relief = (s, w) => .018 * sstep5(-.50, -.63, s) * sstep5(.32, .54, w / greenhouseEdge(s).w);
const SHUT_IN = .0032;                       // from the middle of the shut line to the mouldings
const moulding = under(skin, LINING);

function addLinings(mesh) {
  const door = inset(skin, INNER_DOOR, (tag, [s, w]) => (tag === 'sill' ? .003 : SHUT_IN + relief(s, w)));
  mirrored(mesh, () => panel(mesh, moulding, { outer: door, holes: [WINDOW_CLEAR] }, { zone: ZONE.CARBON, ao: .66, flip: true, pitch: .04 }), true);
  const fixed = loop => ({ outer: inset(skin, loop, tag => (tag === 'shut' ? SHUT_IN : 0)) });
  mirrored(mesh, () => {
    panel(mesh, moulding, fixed(INNER_SHELL), { zone: ZONE.CARBON, ao: .5, flip: true, pitch: .04 });
    // Over the bulkhead it is matt: seen through an open door it would mirror the sky. The recess of the handle comes through it.
    panel(mesh, moulding, { outer: subtract(fixed(INNER_REAR).outer, throughLining('recess')) }, { zone: ZONE.TRIM, ao: .3, flip: true, pitch: .06 });
  });
}

// A profile swept along a line on the skin: points [x, y], x out of the opening and y down from the skin, mm. `place` may move them by the
// place on the line. The ends run on straight by `beyond` metres, under the sill.
function rail(mesh, line, profile, zone, ao, { place = (x, y) => [x, y], beyond = 0, flip = false } = {}) {
  const frames = line.map(([s, w]) => skin.frame(s, w)), last = frames.length - 1;
  const way = i => vNorm(vSub(frames[Math.min(i + 1, last)].p, frames[Math.max(i - 1, 0)].p));
  const rows = frames.map(({ p, n }, i) => {
    const across = vNorm(vCross(way(i), n));
    return profile.map(point => {
      const [x, y] = place(...point, line[i]);
      return vAdd(p, vAdd(vScale(across, x / 1000), vScale(n, -y / 1000)));
    });
  });
  const moved = (i, by) => rows[i].map(p => vAdd(p, vScale(way(i), by)));
  emitLattice(mesh, beyond ? [moved(0, -beyond), ...rows, moved(last, beyond)] : rows, { flip, zone, ao, mirror: false });
}

// From the back of the roof's own edge the frame drops to a woven ledge. A rubber seal stands on its inner edge and meets the door;
// along the pillar it is taller and wider, up to the door's bevel.
const FRAME = [[1.9, 7.6], [1.3, 12], [.6, 17], [-1.2, 20.6], [-3.5, 21.9], [-8, 22.6]];
// Behind the door handle the lip of the recess covers the top of the frame's wall, which begins below it. The ledge makes room for the
// lip in one shallow dip and is back on its line at the seal (006, 007, 016).
const [WALL_TOP, WALL_FOOT] = [FRAME[0][1], FRAME[3][1]], wallAt = pchipPts(FRAME.slice(0, 4).map(([x, y]) => [y, x]));
const DIP = { middle: .4487, half: .021, depth: 4 };
const dip = w => DIP.depth * Math.cos(Math.PI / 2 * Math.min(1, Math.abs(w - DIP.middle) / DIP.half)) ** 2;
const notched = (x, y, [, w]) => {
  const top = Math.min(WALL_FOOT - .6, Math.max(WALL_TOP, 1000 * lipDepth(w) + 1.5));
  const wall = y < WALL_FOOT ? lerp(top, WALL_FOOT, (y - WALL_TOP) / (WALL_FOOT - WALL_TOP)) : y;
  return [y < WALL_FOOT ? wallAt.eval(wall) : x, wall + dip(w) * sstep(-8, -1.2, x)];
};
const SEAL = [[-8, 22.6], [-8.6, 23.8], [-9.4, 22.2], [-11.2, 21], [-13.6, 21], [-15.6, 22.6], [-16.5, 25.6], [-16.5, 31], [-13, 34.5], [6, 34.5], [14, 29], [16, 20]];
const taller = (x, y, [s, w]) => {
  const share = x < -9 ? sstep(.006, .017, relief(s, w)) : 0;
  return [x - 4 * share, y - (y < 25 ? 9 * share : 0)];
};
// The door's own edge returns in the same way, along the opening and along the sill.
const DOOR_RETURN = [[-2.5, 5], [-2.5, 10], [-3, 16], [-4, 19], [-6, 20]], DOOR_FOOT = [[-3, 3], [-10, 8], [-16, 16], [-18, 19], [-23, 20]];
const bevelled = (x, y, [s, w]) => [x - 1000 * relief(s, w) * sstep(4, 20, y), y];
// The sill of the opening rolls inboard to the rim of the cockpit tub and covers the edge of the front bulkhead. Rows are the station,
// then pairs of the distance inboard of the painted edge and down from it, mm.
const SILL = columns([
  [-767, 6, 10, 10, 12, 22, 14, 32, 15, 39, 18, 46, 30], [-700, 7, 10, 11, 12, 22, 13, 32, 14, 41, 20, 51, 42], [-600, 7, 10, 12, 12.5, 24, 13, 33, 14, 42, 20, 53, 42],
  [-545, 7, 9.5, 12, 12, 24, 13, 33, 14, 44, 20, 57, 40], [-400, 8, 9.5, 14, 12, 24, 15, 32, 14, 46, 18, 60, 32], [47.6, 9, 9, 15, 11.5, 24, 15, 32, 14, 46, 17, 63, 27],
], pchipPts, 1000);

const SILL_ENDS = [.0476, -.767], DOOR_FOOT_ENDS = [.0476, -.738];

function addFrame(mesh) {
  const whole = DOOR_EDGE.map(([s, w]) => [s, Math.min(w, .982 * greenhouseEdge(s).w)]), line = thin(skin, whole, .0003, .06);
  // The frame keeps every point behind the door handle, and one beside.
  const dips = p => p && p[0] > 0 && Math.abs(p[1] - DIP.middle) < DIP.half;
  const frameLine = whole.filter((p, i) => line.includes(p) || dips(whole[i - 1]) || dips(p) || dips(whole[i + 1]));
  mirrored(mesh, () => {
    rail(mesh, frameLine, FRAME, ZONE.CARBON, .7, { beyond: .014, place: notched });
    rail(mesh, line, SEAL, ZONE.TRIM, .7, { beyond: .014, place: taller });
    emitLattice(mesh, linspace(...SILL_ENDS, 16).map(s => {
      const { w, h } = greenhouseEdge(s);
      return [0, 2, 4, 6, 8, 10].map(k => [s, w - SILL[k].eval(s), h - SILL[k + 1].eval(s)]);
    }), { zone: ZONE.CARBON, ao: .8, mirror: false });
  });
  mirrored(mesh, () => {
    rail(mesh, line, DOOR_RETURN, ZONE.CARBON, .8, { flip: true, place: bevelled });
    rail(mesh, linspace(...DOOR_FOOT_ENDS, 16).map(s => [s, greenhouseEdge(s).w]), DOOR_FOOT, ZONE.CARBON, .8, { flip: true });
  }, true);
}

export { addFrame, addLinings };
