// Transverse sections of the painted leading edge, in car coordinates.
// 005 supplies the plan sweep. 004 supplies the rounded centre section and
// 001 the bottom silhouette under the lights. The last column is that lower
// silhouette, not the bright rollover on the front face.
import { analyticSurface, clamp, CubicSpline1D, lerp, sstep5, vLerp } from './cad.js';

// Half-breadth, foremost station, top of roll, underside height (metres).
const sections = [
  [0.000, -2.5486, 0.3965, 0.3514],
  [0.100, -2.5443, 0.3968, 0.3523],
  [0.200, -2.5319, 0.3981, 0.3557],
  [0.300, -2.5095, 0.4015, 0.3620],
  [0.400, -2.4712, 0.4085, 0.3693],
  [0.500, -2.4269, 0.4162, 0.3780],
  [0.600, -2.3800, 0.4240, 0.3874],
  [0.680, -2.3391, 0.4312, 0.3940],
  [0.730, -2.3096, 0.4380, 0.3960],
  [0.770, -2.2826, 0.4460, 0.3937],
  [0.810, -2.2518, 0.4565, 0.3790],
  [0.860, -2.2075, 0.4730, 0.3450],
];
const width = sections.map(row => row[0]);
const rail = column => new CubicSpline1D(width, sections.map(row => row[column]), 0);
const front = rail(1), upper = rail(2), lower = rail(3);
// Centre section from the side silhouette, running down from the bonnet,
// through the front tangent and into the underside. Fractions are relative
// to the section's inset and height so neighbouring sections share the roll.
const meridian = [0, 0.13, 0.24, 0.36, 0.43, 0.52, 0.59, 0.65, 0.72, 0.79, 0.91, 1];
const tipInset = new CubicSpline1D(meridian,
  [0.0215, 0.0125, 0.0050, 0.0010, 0, -0.0004, 0.0004, 0.0037, 0.0148, 0.0268, 0.0418, 0.057]);
const tipHeight = new CubicSpline1D(meridian, [1, 0.91, 0.81, 0.70, 0.61, 0.51, 0.435, 0.370, 0.285, 0.20, 0.075, 0], null, 0);

function bezier(a, b, c, d, u) {
  const v = 1 - u;
  return v * v * v * a + 3 * v * u * (v * b + u * c) + u * u * u * d;
}

function formNoseLip(skirt, underside) {
  // The skirts share a longitudinal parameter which is close to arclength.
  // Using one section for both faces fixes the shared hem and its tangent.
  function point(t, p, isReturn) {
    const stock = isReturn ? underside : skirt;
    if (t >= 0.405) return stock.frame(t, p).p;
    const w = t * 2.24;
    const breadth = Math.abs(w);
    const s = front.eval(breadth);
    const top = upper.eval(breadth), foot = lower.eval(breadth);
    const crown = lerp(foot, top, lerp(0.61, 0.44, sstep5(0.04, 0.65, breadth)));
    const topInset = lerp(0.018, 0.0075, sstep5(0.16, 0.32, breadth));
    const outer = sstep5(0.035, 0.305, breadth);
    const bottomInset = lerp(0.057, 0.019, outer);
    let pos;
    if (isReturn) {
      // The exposed painted skin rolls back under itself before the carbon duct.
      pos = [s + bottomInset + p * 0.033, w, foot + 0.0045 * p * p];
    } else if (p < 0.45) {
      const u = p / 0.45;
      pos = [s + bezier(topInset, topInset * 0.50, 0, 0, u), w,
        bezier(top, top - topInset * lerp(0.49, 0.25, sstep5(0.17, 0.30, breadth)),
          crown + (top - crown) * 0.47, crown, u)];
    } else {
      const u = (p - 0.45) / 0.55;
      pos = [s + bezier(0, 0, bottomInset * 0.68, bottomInset, u), w,
        bezier(crown, crown - (crown - foot) * 0.32, foot, foot, u)];
    }
    if (!isReturn && outer < 1) {
      const centre = [s + tipInset.eval(p), w, lerp(foot, top, tipHeight.eval(p))];
      pos = vLerp(centre, pos, outer);
    }
    if (t <= 0.33) return pos;
    return vLerp(pos, stock.frame(t, p).p, sstep5(0.33, 0.405, t));
  }
  const surface = (isReturn, stock) => {
    const nose = analyticSurface((t, p) => point(t, clamp(p, 0, 1), isReturn), 0.00012, 0.0004);
    return { frame: (t, p) => t >= 0.405 ? stock.frame(t, p) : nose.frame(t, p) };
  };
  return [surface(false, skirt), surface(true, underside)];
}

export { formNoseLip };
