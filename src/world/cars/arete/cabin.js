// The cabin: tub, cage, dash with the driver's screen, switch panel, electronics and the inside of the doors. Millimetres, [aft, right, up].
import { ZONE as Z } from '../../carslot.js';
import { lerp, linspace, vNorm, vScale, vSub } from '../rb17/cad.js';
import { circle, filleted, loft, metres, pad, plate, radians, rounded, screw, sheet, stations, tube, turned } from '../rb17/cabinForms.js';
import { CANOPY, DOORS } from './form.js';
import { PART } from './parts.js';
import { SEAT_W, STEERING, addDriverSeat, addPedals, addWheel, here } from './seat.js';

const mm = p => vScale(p, 1000);
// A point `gap` mm inside the canopy at the station s (mm) and the share v of the way from the roof's middle to its foot.
function under(s, v, gap) {
  let a = -1.24, b = 1.9;
  for (let k = 0; k < 40; k++) { const m = (a + b) / 2, f = CANOPY.frame(m, v); if (f.p[0] * 1000 - gap * f.n[0] < s) a = m; else b = m; }
  const { p, n } = CANOPY.frame(a, v);
  return mm(p).map((x, k) => x - gap * n[k]);
}
// The height of the canopy over a place in plan.
function canopyOver(s, w) {
  let a = 0, b = 1;
  for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (under(s, m, 0)[1] < Math.abs(w)) a = m; else b = m; }
  return under(s, (a + b) / 2, 0)[2];
}
// The skin of the door at a station and a height below the shoulder.
function doorSkin(s, h) {
  let a = .5333, b = 1;
  for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (DOORS.frame(s / 1000, m).p[2] * 1000 > h) a = m; else b = m; }
  return DOORS.frame(s / 1000, (a + b) / 2).p[1] * 1000;
}

// ---- The tub ------------------------------------------------------------------------------------------------------------------
const FLOOR = 116, FRONT = -1190, REAR = 392;
function addTub(mesh) {
  // Half a section, from the middle of the floor over the sill to the door. Beside the front wheels the walls stand closer and higher.
  const half = s => {
    const k = Math.min(1, Math.max(0, (s + 960) / 90)), t = k * k * (3 - 2 * k), wall = lerp(566, 628, t), top = lerp(585, 372, t), out = lerp(580, Math.min(doorSkin(Math.max(s, -900), 372) - 24, 905), t);
    return [[0, FLOOR], [180, FLOOR], [360, FLOOR], [wall - 60, FLOOR], [wall - 34, FLOOR + 5], [wall - 14, FLOOR + 20], [wall - 5, FLOOR + 46], [wall + 4, lerp(FLOOR + 46, top - 26, .5)], [wall + 14, top - 26], [wall + 20, top - 9], [wall + 34, top], [lerp(wall + 34, out, .5), top + 2], [out, top - 2]];
  };
  const along = [FRONT, -1080, -990, ...linspace(-965, -865, 9), -760, -560, -300, 0, 220, REAR];
  sheet(mesh, along.map(s => { const h = half(s); return [...h.slice(1).reverse().map(([w, z]) => [s, -w, z]), ...h.map(([w, z]) => [s, w, z])]; }), Z.CARBON, .5);
  // The firewall, and the bulkhead behind the seat, closed up to the roof.
  const front = [[-570, FLOOR], [570, FLOOR], [570, 585], [-570, 585]], wall = (ring, s, way, ao) => { const c = mesh.v(metres([s, 0, 480]), [way, 0, 0], Z.TRIM, ao), ids = ring.map(([w, h]) => mesh.v(metres([s, w, h]), [way, 0, 0], Z.TRIM, ao)); for (let i = 0; i < ids.length; i++) mesh.tri(c, ids[i], ids[(i + 1) % ids.length]); };
  wall(front, FRONT + 4, 1, .3);
  const roof = linspace(0, .97, 22).map(v => under(REAR - 4, v, 5)).map(([, w, h]) => [w, h]), side = [...[690, 640, 560, 480, 420, 372].map(h => [doorSkin(REAR - 4, h) - 16, h]), [648, 372], [628, 200], [600, FLOOR]];
  const right = [...roof, ...side.filter(([, h]) => h < roof.at(-1)[1])];
  wall([...right.slice(1).map(([w, h]) => [-w, h]).reverse(), ...right], REAR - 4, -1, .45);
  // Its ribs, and a hatch.
  for (const w of [-300, 0, 300]) pad(mesh, (x, y, z) => [REAR - 4 - z, w + x, 560 + y], Z.CARBON, 0, 0, 6, 200, 520, 12, 24, 5, .6);
}

// ---- The cage -------------------------------------------------------------------------------------------------------------------
const R = 21;
function addCage(mesh) {
  const pipe = (path, r = R, zone = Z.ALLOY) => tube(mesh, path, r, zone, .8, 14), gap = R + 13, both = draw => mesh.mirrored(draw);
  const HOOP = 262, HEAD = -205, over = s => linspace(.80, 0, 17).map(v => under(s, v, gap));
  const down = (s, foot) => { const top = under(s, .80, gap); return [[s, 610, FLOOR + 8], [s, 640, 380], [s, 652, 600], [s, (top[1] + 660) / 2, (top[2] + 700) / 2]].map(p => [p[0] + (foot ?? 0) * (1 - Math.min(1, p[2] / 700)), p[1], p[2]]); };
  // The main hoop behind the seat, and the bow behind the header.
  const hoop = [...stations([...down(HOOP), over(HOOP)[0]], 4).slice(0, -1), ...over(HOOP)];
  pipe([...hoop, ...hoop.slice(0, -1).reverse().map(([s, w, h]) => [s, -w, h])], 24);
  const bow = [...over(HEAD).slice(3)];
  pipe([...bow, ...bow.slice(0, -1).reverse().map(([s, w, h]) => [s, -w, h])]);
  both(() => {
    // Along the pillar and down beside the dash; along the rail; the door's bars; the stay in the roof.
    const pillar = [...linspace(HEAD, -800, 9).map(s => under(s, lerp(.66, .60, (HEAD - s) / 600), gap)), [-905, 588, 610], [-930, 572, 430], [-940, 560, FLOOR + 8]];
    pipe(stations([...linspace(HOOP, HEAD, 6).slice(0, -1).map(s => under(s, .66, gap)), ...pillar], 3));
    pipe([[-928, 590, 560], [-500, 676, 505], [-100, 688, 430], [HOOP, 640, 400]]); pipe([[-936, 580, 300], [-500, 672, 400], [-100, 690, 505], [HOOP, 648, 600]]);
    pipe([under(HOOP - 10, .28, gap + 4), under(0, .42, gap + 4), under(HEAD + 6, .60, gap + 4)], 17);
    // Gussets at the corners.
    for (const [a, b, c] of [[under(HOOP, .62, gap), under(HOOP - 90, .66, gap), under(HOOP, .80, gap)], [under(HEAD, .58, gap), under(HEAD + 90, .66, gap), under(HEAD - 90, .65, gap)]]) { const n = vNorm(vSub([0, 0, 700], a)); mesh.tri(...[a, b, c].map(p => mesh.v(metres(p), n, Z.ALLOY, .7))); mesh.tri(...[a, c, b].map(p => mesh.v(metres(p), n, Z.ALLOY, .7))); }
  });
  // The diagonal behind the seat and the harness bar.
  const a = hoop.find(p => p[2] > 900), low = [HOOP, 600, 190];
  pipe([[a[0], -a[1] + 6, a[2]], low]); pipe([[HOOP - 6, -640, 716], [HOOP - 6, 640, 716]]);
  // Foam where the helmet could reach.
  tube(mesh, linspace(-150, 170, 9).map(s => vSub(under(s, .66, gap), [0, 0, 0])).map(([s, w, h]) => [s, -w, h]), 34, Z.TRIM, .75, 16);
}

// ---- The dash ----------------------------------------------------------------------------------------------------------------------
const TILT = radians(20), COS = Math.cos(TILT), SIN = Math.sin(TILT), SCREEN = { at: [-612, SEAT_W, 768], halfW: 64, halfH: 38 };
const pod = (x, y, z) => [SCREEN.at[0] - y * SIN + z * COS, SCREEN.at[1] + x, SCREEN.at[2] + y * COS + z * SIN];
function addDash(mesh) {
  // A shelf under the visor that ends in a round brow and folds back under. Its edge bends forward towards the doors.
  const rows = linspace(-1, 1, 41).map(x => {
    const w = 640 * x, back = 100 * Math.abs(x) ** 2.6, sag = 16 * x * x, profile = [];
    for (const [s, h] of [[-1120, 700], [-1050, 716], [-960, 726], [-850, 733], [-760, 736], [-690, 735], [-655, 731], [-632, 721], [-620, 704], [-618, 682], [-624, 650], [-640, 612], [-668, 590], [-720, 580], [-860, 574]]) {
      const S = Math.max(s, -1075) - back * Math.min(1, (Math.max(s, -1075) + 1075) / 375), roof = s < -640 && h > 600 ? canopyOver(S, w) - 16 : 9e3;
      profile.push([S, w, Math.min(h - sag, roof)]);
    }
    return profile;
  });
  sheet(mesh, rows[0].map((_, j) => rows.map(row => row[j])), Z.FLOCK, .85);
  // Vents towards the visor and a strip of carbon along the face.
  for (const w of [-420, -140, 140, 420]) { const at = (x, y, z) => { const s = -845 + y, W = w + x; return [s, W, Math.min(734 - 16 * (W / 640) ** 2, canopyOver(s, W) - 16) + z]; }; pad(mesh, at, Z.TRIM, 0, 0, 1, 170, 26, 6, 10, 2, .5); }
  addScreen(mesh); addCluster(mesh);
}
// The driver's screen stands on the dash with the shift lamps above it.
function addScreen(mesh) {
  const { halfW, halfH } = SCREEN, shell = filleted([[-84, -50, 10], [84, -50, 10], [88, 50, 14], [70, 68, 16], [-70, 68, 16], [-88, 50, 14]]);
  plate(mesh, pod, Z.CARBON, shell, -44, 4, 4, .9, true);
  plate(mesh, pod, Z.TRIM, filleted([[-76, -44, 6], [76, -44, 6], [78, 48, 8], [66, 61, 10], [-66, 61, 10], [-78, 48, 8]]), 3.5, 4.8, .4, .9);
  pad(mesh, pod, Z.METAL, 0, 0, 5.2, 2 * halfW + 5, 2 * halfH + 5, .8, 3, .2, .95, 2);
  const corner = (x, y) => mesh.v(metres(pod(x * halfW, y * halfH, 6)), [COS, 0, SIN], Z.DISPLAY, 1, (1 + x) / 2, (1 - y) / 2);
  mesh.quad(corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1));
  for (let i = 0; i < 15; i++) { const x = 60 * ((2 * i + 1) / 15 - 1); turned(mesh, pod, Z.METAL, x, 52, [[4.6, 3], [5.6, 2.9], [5.6, 2.3]], 12, false); turned(mesh, pod, Z.SHIFTLED, x, 52, [[4.8, 2.4], [5.8, 2.2], [6.3, 1.2]], 12); }
  for (const x of [-46, 46]) pad(mesh, (u, v, z) => [-650 + v, SEAT_W + x + u, 720 + z], Z.ALLOY, 0, 0, 0, 14, 40, 60, 4, 1.5, .7);
}
const DISPLAY = { centre: metres([pod(0, 0, 6)[1], pod(0, 0, 6)[2], pod(0, 0, 6)[0]]), right: [SCREEN.halfW * .001, 0, 0], up: [0, COS * SCREEN.halfH * .001, -SIN * SCREEN.halfH * .001] };
const SHIFT_LAMPS = [(SEAT_W - 60) * .001, (SEAT_W + 60) * .001];

// The switch panel in the middle, turned to the driver: covered switches, lit keys and knobs on a carbon plate, on a post to the floor.
const TURN = radians(-22), LEAN = radians(24);
const board = (x, y, z) => { const t = z * Math.cos(LEAN) - y * Math.sin(LEAN), u = z * Math.sin(LEAN) + y * Math.cos(LEAN); return [-566 + t * Math.cos(TURN) - x * Math.sin(-TURN), -44 + x * Math.cos(TURN) + t * Math.sin(TURN), 560 + u]; };
const LIT = [Z.SWITCH_GREEN, Z.SWITCH_BLUE, Z.SWITCH_YELLOW, Z.SWITCH_CYAN, Z.SWITCH_RED];
function addCluster(mesh) {
  plate(mesh, board, Z.CARBON, filleted([[-98, -130, 16], [98, -130, 16], [104, 120, 18], [-104, 120, 18]]), -26, 0, 3, .85, true);
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    const x = -66 + 44 * i, y = 86 - 40 * j, zone = LIT[(i + 2 * j) % 5];
    turned(mesh, board, zone, x, y, [[-.5, 13], [2.4, 13], [3.2, 12.2], [3.2, 10.4], [2.6, 10.2]], 22, false);
    turned(mesh, board, Z.TRIM, x, y, [[0, 10.4], [4.4, 10], [5.2, 9]], 20);
  }
  for (const [x, zone] of [[-60, Z.SWITCH_YELLOW], [0, Z.SWITCH_BLUE], [60, Z.SWITCH_RED]]) {
    turned(mesh, board, zone, x, -72, [[-.5, 20], [2, 20], [2.6, 19], [2.6, 17]], 28, false);
    turned(mesh, board, Z.TRIM, x, -72, [[0, 17.4], [3, 13], [15, 12.2], [16, 11]], 24); pad(mesh, board, Z.MACHINED, x, -65, 16.3, 2, 9, .6, .6, .2, .95, 1);
  }
  // The master switch under its red guard, and the pull of the extinguisher.
  pad(mesh, board, Z.TOWSTRAP, -40, -112, 7, 46, 18, 14, 4, 2, .9); turned(mesh, board, Z.ALLOY, 40, -112, [[0, 9], [4, 9], [5, 5], [16, 4.4], [17, 3.4]], 16);
  for (const [x, y] of [[-88, 108], [88, 108], [-84, -120], [84, -120]]) screw(mesh, board, x, y, 0, 3.2);
  loft(mesh, [[-690, 470], [-640, 430], [-600, 300], [-590, FLOOR]].map(([s, h], i) => rounded(0, 0, 150 - 10 * i, 92 - 6 * i, 18, 4).map(([x, y]) => [s + y, -30 + x, h])), Z.CARBON, .6);
}

// ---- What stands where a passenger would sit -----------------------------------------------------------------------------------------------
function addElectronics(mesh) {
  const flat = (x, y, z) => [y, x, FLOOR + z], ribbed = (w, s, wide, long, tall) => {
    pad(mesh, flat, Z.METAL, w, s, tall / 2 + 10, wide, long, tall, 8, 3, .75); for (let i = 0; i < 7; i++) pad(mesh, flat, Z.METAL, w, s - long / 2 + (i + .5) * long / 7, tall + 13, wide - 20, 6, 8, 2, 1, .8, 1);
    for (let i = 0; i < 3; i++) turned(mesh, (x, y, z) => [s + long / 2 + z, w + x, FLOOR + y], i ? Z.ALLOY : Z.TOWSTRAP, (i - 1) * wide / 3.4, tall * .5, [[-1, 13], [16, 13], [17, 11], [30, 9]], 16);
  };
  ribbed(270, -470, 200, 230, 74); ribbed(480, -470, 170, 230, 58); ribbed(300, -170, 230, 200, 96);
  // The extinguisher on its cradle, and the bottle with the driver's drink.
  const lying = (x, y, z) => [90 + x, 380 + z, FLOOR + 92 + y];
  turned(mesh, lying, Z.TOWSTRAP, 0, 0, [[-190, 20], [-186, 48], [-166, 68], [-140, 76], [140, 76], [166, 68], [186, 46], [190, 18]], 36, true); turned(mesh, lying, Z.ALLOY, 0, 0, [[186, 16], [212, 16], [216, 12], [236, 12]], 18);
  for (const w of [-90, 90]) turned(mesh, lying, Z.ALLOY, 0, 0, [[w - 12, 77.5], [w + 12, 77.5]], 36, false);
  turned(mesh, (x, y, z) => [-560 + x, 200 + y, FLOOR + z], Z.TRIM, 0, 150, [[0, 38], [170, 38], [186, 24], [200, 18], [214, 18]], 24);
  // The ribbed hose that brings the driver cold air, and the looms along the tunnel.
  const hose = stations([[-150, 470, 214], [-40, 470, 300], [80, 380, 420], [150, 180, 560], [170, -60, 690], [120, -190, 800]], 14);
  loft(mesh, hose.map((p, i) => { const a = hose[Math.max(0, i - 1)], b = hose[Math.min(hose.length - 1, i + 1)], t = vNorm(vSub(b, a)), u = vNorm([t[2], 0, -t[0]]), v = [t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]], r = i % 2 ? 30 : 26; return circle(0, 0, r, 16).map(([x, y]) => p.map((q, k) => q + u[k] * x + v[k] * y)); }), Z.TRIM, .7);
  for (const [w, r, zone] of [[-20, 9, Z.TRIM], [4, 7, Z.TRIM], [24, 6, Z.TOWSTRAP], [44, 8, Z.TRIM]]) tube(mesh, stations([[-1180, w, 300], [-1020, w, 170], [-880, w, FLOOR + 10], [-300, w * 1.1, FLOOR + 10], [240, w, FLOOR + 12], [380, w, 260]], 5), r, zone, .6, 10);
}
// The net beside the driver's head: straps from the hoop to the dash.
function addNet(mesh) {
  const strap = (a, b) => { const d = vNorm(vSub(b, a)), up = [0, 0, 1], side = Math.abs(d[2]) > .8 ? [1, 0, 0] : up; loft(mesh, [a, b].map(p => [[-12, -1.4], [12, -1.4], [12, 1.4], [-12, 1.4]].map(([x, y]) => p.map((q, k) => q + side[k] * x + (k === 1 ? y : 0)))), Z.WEBBING, .9); };
  const at = (t, h) => [lerp(-250, 236, t), SEAT_W + lerp(262, 268, t), lerp(lerp(640, 790, h), lerp(640, 900, h), t)];
  for (const h of [0, .33, .67, 1]) strap(at(0, h), at(1, h)); for (const t of [.02, .25, .5, .75, .98]) strap(at(t, 0), at(t, 1));
}

// ---- The doors, from inside -------------------------------------------------------------------------------------------------------------------
function addDoorCards(mesh) {
  mesh.mirrored(() => {
    const along = linspace(-690, 300, 15), rows = along.map(s => { const at = h => doorSkin(s, h); return [[Math.min(at(640), at(676)) - 12, 676], [Math.min(at(640), at(676)) - 34, 668], [at(610) - 48, 640], [at(560) - 56, 570], [at(480) - 74, 500], [at(420) - 70, 440], [at(400) - 40, 402], [at(395) - 14, 392]].map(([w, h]) => [s, w, h]); });
    sheet(mesh, rows, Z.CARBON, .7, -1);
    tube(mesh, stations([[-120, 0, 610], [-150, -26, 600], [-240, -34, 594], [-330, -26, 600], [-360, 0, 610]], 4).map(([s, d, h]) => [s, doorSkin(s, h) - 52 + d, h]), 9, Z.TOWSTRAP, .85, 10);
  });
}
// Mirrored parts carry the numbers of both doors.
function addDoors(mesh) {
  const start = mesh.vertexCount; addDoorCards(mesh); const half = (mesh.vertexCount - start) / 2;
  for (let k = start; k < mesh.vertexCount; k++) mesh.part[k] = k < start + half ? PART.DOOR_R : PART.DOOR_L;
}

function addCabin(mesh) {
  addTub(mesh); addCage(mesh); addDash(mesh); addElectronics(mesh); addNet(mesh); addDoors(mesh);
  const belt = addDriverSeat(mesh), pedals = addPedals(mesh); addWheel(mesh);
  return { steering: STEERING, display: DISPLAY, shiftLights: SHIFT_LAMPS, driverRig: { pedals, belt } };
}
void here;

export { addCabin, under };
