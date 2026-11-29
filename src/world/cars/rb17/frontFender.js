// Painted front wheel cover, measured in the car's [s,w,h] frame.
import { CubicSpline1D, cubicPts, sstep5 } from './cad.js';

// Follow the foot of the bank, rather than stacking a bump onto a flat
// bonnet. In 002 the bank is steepest beside the bay; 005 and 011 show
// that the outboard crown is one uninterrupted sheet all the way to its lip.
const toe = cubicPts([[-2.42,.550], [-2.09,.550], [-1.93,.554], [-1.77,.567],
  [-1.60,.580], [-1.44,.600], [-1.28,.636], [-1.11,.648], [-.90,.646]]);
const offsets = [-.080,-.026,.016,.056,.120,.210,.310,.430];
const sections = [
  // Axial station, then transverse heights in metres at the offsets above.
  [-2.42, .418,.416,.414,.410,.402,.384,.357,.319],
  [-2.26, .479,.477,.474,.471,.464,.448,.417,.372],
  [-2.09, .510,.516,.524,.532,.546,.551,.529,.482],
  [-1.93, .520,.533,.562,.598,.631,.651,.646,.614],
  [-1.77, .534,.548,.603,.668,.710,.728,.734,.722],
  [-1.60, .556,.571,.635,.704,.746,.760,.768,.758],
  [-1.44, .586,.605,.668,.718,.747,.760,.766,.758],
  [-1.28, .618,.635,.673,.710,.737,.750,.748,.736],
  [-1.11, .639,.649,.665,.684,.705,.716,.708,.691],
  [ -.90, .648,.643,.642,.645,.653,.657,.649,.635],
];
const stations = sections.map(row => row[0]);
const heights = offsets.map((_, j) => new CubicSpline1D(stations, sections.map(row => row[j+1])));
const crossSections = new Map();
function fenderHeight(s, w) {
  let cross = crossSections.get(s);
  if (!cross) {
    cross = new CubicSpline1D(offsets, heights.map(rail => rail.eval(s)));
    if (crossSections.size >= 128) crossSections.clear();
    crossSections.set(s, cross);
  }
  return cross.eval(w - toe.eval(s));
}

function fenderWeight(s, w) {
  if (s <= -2.42 || s >= -1.01 || w < .43) return 0;
  const bank = toe.eval(s);
  return sstep5(-2.42, -2.27, s) * (1 - sstep5(-1.24, -1.01, s))
    * sstep5(bank - .102, bank - .012, w);
}

// The painted roof of the front wheel exit crosses the forebody/sidepod
// construction joint. 003 and 011 show a shallow crossfall under the mirror.
const exitBelt = cubicPts([[-1.30,.727], [-1.12,.695], [-.98,.660], [-.88,.644],
  [-.78,.638], [-.65,.636], [-.52,.632], [-.38,.622], [-.23,.600]]);
const exitBreadth = cubicPts([[-1.30,1.006], [-1.10,.982], [-.97,.980], [-.88,.955],
  [-.77,.882], [-.64,.805], [-.55,.790], [-.40,.812], [-.23,.848]]);
function exitRoofHeight(s, w) {
  const across = w - exitBreadth.eval(s);
  return exitBelt.eval(s) - across * (.13 + .17 * across);
}
const exitRoofWeight = (s, w) => sstep5(-1.30, -1.00, s) * (1 - sstep5(-.60, -.25, s))
  * sstep5(.565, .76, w);

const fenderToe = s => toe.eval(s);
export { fenderHeight, fenderWeight, exitRoofHeight, exitRoofWeight, fenderToe };
