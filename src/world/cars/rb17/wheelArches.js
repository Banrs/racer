// Wheel arches of the RB17: a dark carbon liner over each tyre and the fence ahead of each front one.
// The body closes the arches from above, so a liner is a plain vault between the reach of the tyre at full travel and
// lock and the lowest parts of the fender. Millimetres; angles in degrees about the hub, from aft towards the top.
import { ZONE } from '../../carslot.js';
import { analyticSurface, clamp, columns, emitThickSurface, lerp, linspace, pchipPts } from './cad.js';
import { PKG } from './package.js';
import { loft } from './rearShapes.js';
import { MM } from './wheelLathe.js';

const ARCH = {
  front: {
    s: PKG.sFront, h: PKG.tyreF.loadedH, rows: 30, shoulder: 958,
    // Edge beside the suspension bay: [angle, half width].
    // In front it runs down the outer side of the fence, just behind its rounded edge.
    bay: [[35, 684], [63, 680], [92, 682], [106, 682], [132, 636], [160, 621], [171, 617], [181, 626], [189, 641], [195, 654], [201, 664], [206, 671]],
    // How far the skin turns down towards that edge, over `reach`. Behind the top of the wheel it comes close to the tyre,
    // so that nobody looks past it at the inside of the fender. Ahead of it the bonnet lies low beside the opening.
    curl: [[35, 0], [48, 26], [60, 45], [80, 38], [92, 35], [102, 36.5], [110, 42], [120, 50], [135, 50], [160, 31], [171, 34], [181, 37], [206, 36]], reach: 150,
    crown: [[35, 407], [55, 402.5], [70, 398.6], [92, 394.5], [105, 396], [120, 400.5], [140, 399], [160, 391.5], [180, 389.5], [193, 397], [206, 415]],
    // Edge tucked behind the hem of the fender: [angle, half width, radius].
    hem: [[35, 1018, 398], [55, 1025, 389], [92, 1026, 383], [130, 1022, 382], [156, 1021, 384], [180, 1000, 387], [206, 982, 404]],
    // Lower end towards the front: [half width, angle]. It is level from the fence to the leg (002).
    end: [[620, 203], [880, 203], [1000, 206]],
  },
  rear: {
    s: PKG.sRear, h: PKG.tyreR.loadedH, rows: 28, shoulder: 975,
    // View 003: dark behind the wheel, down to 44 degrees. View 008: dark behind the upper gills, up to 155 degrees, and
    // open below them.
    bay: [[44, 700], [58, 690], [80, 662], [105, 655], [126, 638], [145, 616], [154, 622], [165, 676], [171, 672], [182, 624], [198, 575], [215, 564]],
    // View 004 looks straight through both arches above the tyres, from 62 to 73 degrees: hardly any return there.
    curl: [[44, 0], [58, 4], [74, 14], [85, 29], [96, 43], [115, 39], [215, 39]], reach: 118,
    // The tyre comes to 405 above the hub at full travel. The lip of the slot in the fender hangs through the liner from 72 to 92 degrees.
    crown: [[44, 404], [58, 406.5], [70, 409], [94, 409.5], [115, 408], [139, 405], [152, 402], [175, 394], [190, 392], [200, 396.5], [215, 410]],
    hem: [[44, 1022, 398], [52, 1019, 396], [62, 1023, 395], [75, 1031, 395], [92, 1034, 395], [130, 1033, 392], [146, 1028, 392], [160, 1015, 391], [180, 1000, 389], [200, 990, 399], [215, 988, 412]],
    end: [[560, 215], [1040, 215]],
  },
};

// Shares of the way from the bay to the hem: close together on the two turns, wide apart on the vault.
const ACROSS = [0, .05, .115, .195, .29, .4, .62, .83, .9, .955, 1];

// Height of the front liner at a station over the middle of the tyre, where it runs level across the car.
function linerHeight(station) {
  const { s, h, crown } = ARCH.front, [vault] = columns(crown), along = (station - s) / MM;
  let turn = 90;
  for (let i = 0; i < 6; i++) turn = Math.acos(along / vault.eval(turn)) * 180 / Math.PI;
  return h + Math.sqrt(vault.eval(turn) ** 2 - along ** 2) * MM;
}

// `shoulder` is the half width where the skin starts to drop towards the hem.
function addLiner(mesh, { s, h, rows, shoulder, bay, curl, reach, crown, hem, end }) {
  const [inner] = columns(bay), [vault] = columns(crown), [outer, low] = columns(hem), [last] = columns(end), [bend] = columns(curl, pchipPts);
  const first = bay[0][0], limit = bay.at(-1)[0];
  const skin = analyticSurface((turn, v) => {
    // Only the last third of the rows leans towards the slanting lower end.
    const w = lerp(inner.eval(turn), outer.eval(turn), v), lean = clamp((turn - first) / (limit - first), 0, 1) ** 4;
    const angle = turn - (limit - last.eval(clamp(w, 620, 1000))) * lean, phi = angle * Math.PI / 180, top = vault.eval(angle);
    const down = bend.eval(angle) * Math.max(0, 1 - (w - inner.eval(angle)) / reach) ** 2.5;
    const drop = (top - low.eval(angle)) * clamp((w - shoulder) / (outer.eval(angle) - shoulder), 0, 1) ** 2, r = top - down - drop;
    return [s + r * Math.cos(phi) * MM, w * MM, h + r * Math.sin(phi) * MM];
  }, .01, 1e-4);
  emitThickSurface(mesh, skin, linspace(first, limit, rows), ACROSS, 1.5 * MM, { zone: ZONE.CARBON, ao: (_, v) => .2 + .1 * v });
}

// A fence stands between the front tyre and the bay, from the edge of the liner down to a free toe just behind the plate that
// runs aft from the wing. 001 and 002 show the breadth of both edges at each height and the lit plate below the toe, 010 how far
// the edges lie aft. Downwards the fence sweeps aft, and its front edge runs round into the bottom. It ends short of the tyre at
// full lock. A row is the front edge [aft of the axle, half width, height], the rear edge and the share of the thickness.
const FENCE = [
  [[-263, 664.5, 75], [-236.5, 639, 75], .45], [[-267, 666.4, 76.4], [-239, 640.2, 77.6], .85], [[-275, 669, 81.2], [-243, 642.2, 84], 1], [[-284, 671, 87], [-248, 643.8, 91.5], 1],
  [[-295, 672.3, 95.5], [-254, 645, 101], 1], [[-307, 672.6, 110], [-262, 645, 116], 1], [[-320, 671.6, 133], [-272, 643.5, 139], 1], [[-337, 669, 174], [-285, 640.5, 177], 1],
  [[-349, 663.3, 215], [-292, 636.3, 216], 1], [[-356, 653, 255], [-295.5, 631, 255], 1], [[-357.5, 640, 295], [-296.5, 622, 295], 1], [[-357, 625, 345], [-296.5, 607, 345], 1], [[-355, 616, 408], [-297, 600, 408], 1],
];
const FENCE_SIDE = [[1, .4], [.95, .7], [.62, 1.5], [.3, 2.7], [.1, 3.7]];   // [share of the length, half thickness]
const NOSE = 4, NOSE_ANGLES = [60, 0, -60];   // radius of the front edge and the angles of its points, in degrees

// A closed ring round the fence, from the rear edge along the outer side, round the nose and back along the inner side.
function fenceRing([s0, w0, h0, s1, w1, h1, thick]) {
  // Seen from above it leaves the front edge at an angle and ends along the car.
  const bend = [s0 + .45 * (s1 - s0), w1 + .06 * (w0 - w1)];
  const at = t => [0, 1].map(k => lerp(lerp([s0, w0][k], bend[k], t), lerp(bend[k], [s1, w1][k], t), t));
  const heading = t => { const [p, q] = [at(t - .01), at(t + .01)], l = Math.hypot(q[0] - p[0], q[1] - p[1]); return [(q[0] - p[0]) / l, (q[1] - p[1]) / l]; };
  // A point beside the middle line at t, `back` along it and `side` across it.
  const place = (t, back, side) => {
    const [s, w] = at(t), [ds, dw] = heading(t);
    return [PKG.sFront + (s + back * ds - side * dw) * MM, (w + back * dw + side * ds) * MM, lerp(h0, h1, t) * MM];
  };
  const side = sign => FENCE_SIDE.map(([t, half]) => place(t, 0, sign * thick * half));
  const nose = NOSE_ANGLES.map(a => a * Math.PI / 180).map(a => place(0, NOSE * (1 - Math.cos(a)), thick * NOSE * Math.sin(a)));
  const outer = side(1);
  return [...outer, ...nose, ...side(-1).reverse(), outer[0]];
}

function addFence(mesh) {
  const edges = columns(FENCE.map((row, i) => [i, ...row.flat()]));
  const rings = linspace(0, FENCE.length - 1, 21).map(u => fenceRing(edges.map(edge => edge.eval(u))));
  loft(mesh, rings, { ao: .55, ends: [true, false] });   // the upper end lies in the liner
}

function addWheelArches(mesh) {
  addLiner(mesh, ARCH.front);
  addLiner(mesh, ARCH.rear);
  addFence(mesh);
}

export { addWheelArches, linerHeight };
