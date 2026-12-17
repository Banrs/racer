// The two steep banks of the top skin. The skin (skin.js) is one fair height field on 20 mm knots, and a field that
// fair cannot turn as tightly as the walls that stand on it: the flank of the front fender beside the suspension
// bay, and the wheel-side wall of the rear haunch that the five extractor mouths are cut into. Each is a ramp
// between a foot line and a knee line in plan, rounded at both (bankRamp), whose rise along its length is
// solved together with the skin under it (tools/rb17/skin/solve.py). Car frame, metres.
import { cubicPts } from './cad.js';
import { fenderToe } from './frontFender.js';

// Section of a bank that stands on a fair surface: 0 before its foot, 1 beyond its knee, straight between. t runs
// from 0 at the foot line to 1 at the knee line; the corners are rounded over 2a and 2b of that span, C3 throughout.
const _ease = (u) => (u <= 0 ? 0 : u >= 1 ? u - 0.5 : u * u * u * u * (u * u - 3 * u + 2.5));
const bankRamp = (t, a, b) => 2 * a * _ease((t + a) / (2 * a)) - 2 * b * _ease((t - 1 + b) / (2 * b));

// Foot of the haunch wall: the inboard toes of the extractor mouths in plan 005, carried on fore and aft.
const wallFoot = cubicPts([[.50, .571], [.76, .568], [.98, .578], [1.18, .598], [1.35, .610], [1.46, .614],
  [1.58, .616], [1.72, .622], [1.85, .632], [2.01, .648], [2.16, .661]]);
// Breadth in plan from foot to knee. The wall is steepest across the mouths, where 005 and 008 give the toe and the
// turned lip of each mouth 10 to 14 mm apart and some 45 mm different in height; it lies back at both ends.
const wallSpan = cubicPts([[.60, .140], [.72, .130], [.80, .116], [.86, .090], [.92, .066], [1.00, .050], [1.10, .041],
  [1.20, .037], [1.30, .033], [1.40, .030], [1.50, .030], [1.60, .037], [1.70, .050], [1.80, .068], [1.90, .079],
  [2.00, .082], [2.20, .082]]);
// The fender's flank rises from the outer rim of the bay; in 002 it is steepest beside the bay and its knee is the
// crisp inner edge of the crown.
const flankSpan = cubicPts([[-2.30, .134], [-2.14, .132], [-2.00, .126], [-1.90, .117], [-1.80, .112], [-1.65, .111],
  [-1.55, .104], [-1.47, .096], [-1.40, .092], [-1.32, .095], [-1.22, .100], [-1.00, .102], [-.86, .102]]);

// Behind the cockpit the engine cover's painted flank drops from the carbon edge (the sill) onto the flat floor of
// the flow channel that runs between it and the haunch's gilled wall into the rear bay (008, 005). Near vertical at
// the front, hidden from above, it lies back to about 45 degrees at the bay's inboard rim. Its foot in plan, and the
// carbon edge it rises to (greenhouseEdge, tabled here: package.js imports the skin). See tools/rb17/skin/channel.py.
const coverFoot = cubicPts([[.25, .500], [.35, .488], [.45, .470], [.60, .450], [.75, .438], [.90, .430], [1.02, .428],
  [1.20, .428]]);
const carbonEdge = cubicPts([[.20, .484], [.28, .461], [.36, .430], [.44, .396], [.52, .361], [.60, .327], [.68, .299],
  [.76, .278], [.84, .260], [.92, .247], [1.00, .236], [1.08, .226], [1.16, .217], [1.24, .209]]);

// s0..s1 is the run of the rise's spline; a and b round the foot and the knee. An inboard bank rises toward the
// centre line from its foot.
const BANKS = {
  flank: { s0: -2.30, s1: -.85, foot: s => fenderToe(s) - .030, span: s => flankSpan.eval(s), a: .40, b: .40 },
  wall: { s0: .60, s1: 2.20, foot: s => wallFoot.eval(s), span: s => wallSpan.eval(s), a: .20, b: .40 },
  cover: { s0: .25, s1: 1.20, foot: s => coverFoot.eval(s), span: s => Math.max(.02, coverFoot.eval(s) - carbonEdge.eval(s)),
    a: .25, b: .35, inboard: true },
};
const bankShape = (bank, s, w) => (s <= bank.s0 || s >= bank.s1 ? 0
  : bankRamp((bank.inboard ? bank.foot(s) - Math.abs(w) : Math.abs(w) - bank.foot(s)) / bank.span(s), bank.a, bank.b));

export { BANKS, bankShape };
