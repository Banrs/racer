// What is bolted on: the door mirrors, the wiper, aerials, the tow loops, the valves and the switches a marshal looks for.
// Millimetres, [aft, right, up].
import { ZONE as Z } from '../../carslot.js';
import { lerp, linspace, vAdd, vCross, vNorm, vScale, vSub } from '../rb17/cad.js';
import { circle, filleted, loft, mark, metres, pad, plate, radians, rounded, screw, stations, tube, turned } from '../rb17/cabinForms.js';
import { CANOPY, DOORS, TAIL } from './form.js';
import { place } from './cuts.js';
import { bodyFrame } from './body.js';
import { PART } from './parts.js';

const mm = p => vScale(p, 1000);
// A frame that stands on a skin at p, its z along the normal n and its y as near as it can to `up`.
function standing(p, n, up = [-1, 0, 0]) {
  const z = vNorm(n), x = vNorm(vCross(up, z)), y = vCross(z, x);
  return (a, b, c) => p.map((q, k) => q + x[k] * a + y[k] * b + z[k] * c);
}
const onCanopy = (s, w, up) => { const { p, n } = CANOPY.frame(...place(CANOPY, 'plan', s, Math.abs(w))); return standing(mm([p[0], w < 0 ? -p[1] : p[1], p[2]]), [n[0], w < 0 ? -n[1] : n[1], n[2]], up); };
const onBody = (s, w, up) => { const { p, n } = bodyFrame(s, w); return standing(mm([p[0], w < 0 ? -p[1] : p[1], p[2]]), [n[0], w < 0 ? -n[1] : n[1], n[2]], up); };

// ---- The mirrors ----------------------------------------------------------------------------------------------------------------------
// A slim pod on a blade that grows out of the shoulder of the door. The glass is turned to the driver; the renderer aims its picture.
const MIRROR = { s: -.640, w: 1.000, h: .868, toe: .36, tilt: .03, half: .092, tall: .046 };
function addMirror(mesh) {
  const { s, w, h, toe, tilt } = MIRROR, ct = Math.cos(toe), st = Math.sin(toe);
  // x outward along the glass, y up, z towards the driver
  const at = (x, y, z) => [s * 1000 + st * x + ct * z, w * 1000 + ct * x - st * z, h * 1000 + y - tilt * z], N = vNorm([ct, -st, -tilt]);
  // The pod: six planes that meet in creases and close to a blunt nose. k draws its outline in towards the middle.
  const outline = filleted([[-102, -26, 18], [-80, -45, 20], [84, -40, 18], [108, -8, 18], [88, 34, 18], [-86, 45, 20]], .12);
  const ring = (z, k, shift = 0) => outline.map(([x, y]) => at((x - 2) * k + 2 + shift, y * k + 4 * (1 - k), z));
  loft(mesh, [ring(6, .95), ring(5.4, .978), ring(3, .996), ring(0, 1), ...linspace(.08, .985, 13).map(t => ring(-128 * t, (1 - t ** 2.5) ** .62, -14 * t * t)), ring(-128, .05, -14)], Z.CARBON, .95);
  // The rim turns in, and the glass lies in it.
  loft(mesh, [ring(6, .95), ring(5, .93), ring(-1, .925)], Z.TRIM, .5, false, { hollow: true });
  const face = outline.map(([x, y]) => [(x - 2) * .925 + 2, y * .925]), rows = [1, .75, .5, .25].map(k => face.map(([x, y]) => { const X = x * k, Y = y * k, p = at(X, Y, -1 + .8 * (1 - k * k)); return mesh.v(metres(p), vAdd(N, vScale([st, ct, 0], .02 * X / 100)), Z.MIRROR, 1); }));
  const hub = mesh.v(metres(at(0, 0, -.2)), N, Z.MIRROR, 1), n = face.length;
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; for (let r = 1; r < rows.length; r++) mesh.quad(rows[r - 1][i], rows[r - 1][j], rows[r][j], rows[r][i]); mesh.tri(rows.at(-1)[i], rows.at(-1)[j], hub); }
  // The blade: an aerofoil from the door's shoulder up into the pod.
  const foot = mm(DOORS.frame(-.585, .5333).p), top = at(-52, -30, -48);
  const wing = (p, chord, thick, lean) => circle(0, 0, 1, 22).map(([a, b]) => [p[0] + a * chord / 2 + lean * a, p[1] + b * thick / 2 * (1 - .55 * a), p[2]]);
  loft(mesh, linspace(0, 1, 9).map(t => { const p = foot.map((x, k) => lerp(x, top[k], t)); p[1] += 26 * Math.sin(Math.PI * t) * (1 - t) - 8 * (1 - t); p[2] -= 10 * (1 - t); return wing(p, lerp(132, 92, Math.sqrt(t)), lerp(26, 18, t), 0); }), Z.CARBON, .9);
}
function addMirrors(mesh) {
  const start = mesh.vertexCount; mesh.mirrored(() => addMirror(mesh)); const half = (mesh.vertexCount - start) / 2;
  for (let k = start; k < mesh.vertexCount; k++) mesh.part[k] = k < start + half ? PART.DOOR_R : PART.DOOR_L;
}

// ---- The wiper -------------------------------------------------------------------------------------------------------------------------
// One arm on the middle of the cowl, parked upright on the glass.
function addParkedWiper(mesh) {
  const line = linspace(-1.105, -.40, 26).map(s => { const { p, n } = CANOPY.frame(...place(CANOPY, 'plan', s, .012 + .020 * (s + 1.105))); return { p: mm(p), n }; });
  const over = (k, up) => vAdd(line[k].p, vScale(line[k].n, up)), box = (p, n, w, t) => { const side = [0, 1, 0], up = n; return [[-1, 0], [1, 0], [.8, 1], [-.8, 1]].map(([a, b]) => p.map((q, i) => q + side[i] * a * w / 2 + up[i] * b * t)); };
  loft(mesh, line.slice(3).map(({ p, n }) => box(vAdd(p, vScale(n, .5)), n, 5, 9)), Z.TRIM, .8);
  loft(mesh, line.slice(3).map(({ p, n }, i, all) => box(vAdd(p, vScale(n, 9)), n, lerp(6, 11, Math.sin(Math.PI * i / (all.length - 1))), 9)), Z.TRIM, .95);
  loft(mesh, stations([[...over(0, 16), 20], [...over(3, 34), 17], [...over(9, 38), 13], [...over(14, 27), 9]], 5).map(([s, w, h, wide]) => rounded(0, 0, wide, 9, 3, 2).map(([a, b]) => [s, w + a, h + b])), Z.TRIM, .95);
  const pivot = standing(over(0, 0), [-.35, 0, 1]); turned(mesh, pivot, Z.METAL, 0, 0, [[-24, 17], [12, 17], [18, 14], [26, 13], [28, 10]], 24);
}

// ---- Roof, tail and flanks ------------------------------------------------------------------------------------------------------------------
function addAerials(mesh) {
  const fin = onCanopy(.46, 0); pad(mesh, fin, Z.TRIM, 0, 0, 2, 46, 132, 5, 21, 2, .9);
  loft(mesh, linspace(0, 1, 9).map(t => { const thin = 5.2 * (1 - .35 * t), from = -56 + 58 * t ** .8; return [[-thin, from + 14], [-thin * .55, from + 3], [0, from], [thin * .55, from + 3], [thin, from + 14], [thin * .8, 40], [0, 50], [-thin * .8, 40]].map(([x, y]) => fin(x, -y, 4 + 44 * t)); }), Z.TRIM, .95);
  const at = onCanopy(.20, -.27); turned(mesh, at, Z.CARBON, 0, 0, [[0, 34], [6, 33], [11, 28], [13, 18]], 30);
}
// The filler on the left haunch, the air jacks' valve, and by the screen the isolator and the pull of the extinguisher.
function addServicePoints(mesh) {
  const filler = onBody(.62, -.80);
  turned(mesh, filler, Z.TRIM, 0, 0, [[-1, 58], [2.4, 58], [3.4, 56], [3.4, 50]], 40); turned(mesh, filler, Z.ALLOY, 0, 0, [[2, 46], [6, 46], [8, 44], [8, 34], [5, 32]], 40); turned(mesh, filler, Z.METAL, 0, 0, [[4, 31], [5.5, 28]], 30);
  for (let i = 0; i < 6; i++) { const a = i * Math.PI / 3; screw(mesh, filler, 53 * Math.cos(a), 53 * Math.sin(a), 3.2, 2.4); }
  const jack = onBody(.50, .82); turned(mesh, jack, Z.TRIM, 0, 0, [[-1, 26], [2, 26], [3, 24]], 28); turned(mesh, jack, Z.ALLOY, 0, 0, [[2, 13], [12, 13], [13, 11], [13, 6], [8, 5.6]], 22);
  const cowl = (w, colour) => { const at = onBody(-1.02, w); turned(mesh, at, Z.METAL, 0, 0, [[-1, 15], [2, 15], [3, 13.6]], 24); tube(mesh, linspace(0, 360, 19).slice(0, 18).concat([0]).map(a => at(11 * Math.cos(radians(a)), 11 * Math.sin(radians(a)), 6)), 2, colour, .95, 8); };
  cowl(-.70, Z.TOWSTRAP); cowl(-.655, Z.ALLOY);
}
// Loops of webbing to pull the car by, front and rear.
function addTowLoops(mesh) {
  const loop = (points, wide) => loft(mesh, stations(points, 5).map(([s, w, h], i, all) => { const a = all[Math.max(0, i - 1)], b = all[Math.min(all.length - 1, i + 1)], t = vNorm(vSub(b.slice(0, 3), a.slice(0, 3))), out = vNorm(vCross(t, [0, 1, 0])); return [[-1, -1.5], [1, -1.5], [1, 1.5], [-1, 1.5]].map(([x, y]) => [s + out[0] * y, w + x * wide / 2, h + out[2] * y]); }), Z.TOWSTRAP, .95);
  loop([[-2140, -470, 196], [-2200, -470, 190], [-2246, -470, 176], [-2250, -470, 160], [-2220, -470, 150], [-2140, -470, 156]], 24);
}
function addFittings(mesh) { addMirrors(mesh); addParkedWiper(mesh); addAerials(mesh); addServicePoints(mesh); addTowLoops(mesh); }
void [TAIL, plate, mark];

export { MIRROR, addFittings };
