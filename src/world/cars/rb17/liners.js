// The duct that the gills in the painted side look into. Car frame [s aft, w right, h up] in metres.
import { columns, emitLattice, linspace, vAdd, vScale } from './cad.js';
import { ZONE } from '../../carslot.js';

// The duct lies along the sloping face of the side: it is measured from a point on that face, down the slope and square to it.
const FACE = [0, .700, .55], DOWN = [0, .8, -.6], OUT = [0, .6, .8];
// [station, upper end, lower end, both down the slope, height above the face]
const DUCT = [
  [-.335, -.143, .132, .014], [-.122, -.137, .178, -.006], [.070, -.098, .224, -.030], [.215, -.056, .238, -.052], [.366, -.018, .254, -.077],
  [.510, .018, .261, -.108], [.648, .047, .263, -.145], [.716, .074, .258, -.168], [.785, .116, .247, -.187], [.820, .155, .232, -.195],
];
// Either end turns inwards over a small edge: [distance from the end, depth below the face of the duct].
const RETURN = [[.009, .045], [0, .007], [.003, .001]];

function addLiners(mesh) {
  const [top, bottom, height] = columns(DUCT);
  emitLattice(mesh, linspace(DUCT[0][0], DUCT.at(-1)[0], 24).map(s => {
    const a = top.eval(s), b = bottom.eval(s), h = height.eval(s);
    const at = (down, out) => vAdd(vAdd([s, 0, 0], FACE), vAdd(vScale(DOWN, down), vScale(OUT, out)));
    return [
      ...RETURN.map(([x, depth]) => at(a + x, h - depth)),
      ...linspace(a + .010, b - .010, 5).map(x => at(x, h)),
      ...RETURN.toReversed().map(([x, depth]) => at(b - x, h - depth)),
    ];
  }), { zone: ZONE.CARBON, ao: .85 });
}

export { addLiners };
