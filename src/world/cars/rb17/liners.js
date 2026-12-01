// Unpainted skins behind the openings of the body: what one sees past the rolled edges.
import { ZONE } from '../../carslot.js';
import { analyticSurface, clamp, emitThickSurface, lerp, linspace, pchipPts, sstep5 } from './cad.js';
import { MOUTH_LIP } from './panelData.js';

// ---- roof of the mouth behind the front wheel ----------------------------------------------------------------------------
// Runs inboard from the rolled lip and drops a little (006 sees its inner edge against the daylight of the wheel bay).
const roofLip = MOUTH_LIP.filter((p) => p[2] > 0.585 && p[0] < -0.652);
// it starts behind the painted flange of the lip (sideCarbon.js)
const lipAt = [0, 1, 2].map((k) => pchipPts(roofLip.map((p, i) => [i / (roofLip.length - 1), p[k] - p[k + 3] * .0086 + p[k + 6] * .0105])));
const innerW = pchipPts([[-1.02, .735], [-.96, .715], [-.86, .675], [-.76, .655], [-.65, .690]]);
const innerH = pchipPts([[-1.02, .584], [-.90, .587], [-.76, .592], [-.65, .600]]);
function addMouthRoof(mesh) {
  const roof = analyticSurface((u, v) => {
    const t = clamp(u, 0, 1), q = clamp(v, 0, 1), a = lipAt.map((c) => c.eval(t)), s = lerp(a[0], a[0] - .02 * (1 - t), q);
    const w = lerp(a[1], innerW.eval(a[0]), q), drop = sstep5(0, .75, q);
    return [s, w, lerp(a[2], innerH.eval(a[0]), drop) - .010 * sstep5(.90, 1, q) ** 2];
  }, 4e-4, 4e-4);
  emitThickSurface(mesh, roof, linspace(0, 1, 60), linspace(0, 1, 26), .0022, { zone: ZONE.CARBON, ao: .62 });
}

function addLiners(mesh) {
  addMouthRoof(mesh);
}

export { addLiners };
