// Reclined shells, restraints and the lateral head surrounds.
// Read from the photographs of the running car in July 2026: the stepped carbon side plate with suede over its top edge
// and inner face, the block of the headrest with one stitched seam, black webbing and pierced alloy adjusters.
// The passenger sits beside and slightly behind the driver, for the width of the shoulders (Newey: "slightly staggered");
// how far, the lower seat and the belts' anchorages are estimates.
import { ZONE as Z } from '../../carslot.js';
import { bisector, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { loft, pad, plate, turned, rounded, stations } from './cabinForms.js';

const STAGGER = 115;    // mm

function seatShell(mesh, w) {
  // Stations follow the path from the knee roll through the hip to the
  // shoulder. In section the wings turn progressively further forward.
  const path = stations([
    // aft, height, half-width, bolster depth, section pitch in degrees
    [-516, 328, 161, 33,  9], [-489, 317, 172, 53,  0], [-430, 286, 179, 74, -6],
    [-346, 252, 186, 105, -4], [-274, 234, 189, 118, 2], [-218, 238, 188, 113, 15],
    [-177, 259, 185, 98, 38], [-148, 301, 183, 92, 59], [-128, 359, 179, 95, 70],
    [-105, 426, 173, 93, 73], [-80, 507, 176, 85, 74], [-54, 583, 189, 72, 74],
    [-32, 655, 192, 58, 76], [-22, 698, 182, 47, 80], [-13, 742, 145, 24, 84],
  ], 4);
  function shellSection([s, h, half, depth, degrees], cushion, fullness) {
    const t = degrees * Math.PI / 180, dy = Math.cos(t), ds = -Math.sin(t);
    const point = (x, z) => [s + z * ds, w + x, h + z * dy];
    const span = cushion ? half - 16 : half, wall = cushion ? 4 + 14 * fullness : 5;
    const arc = x => depth * (.21 * x ** 2 + .79 * x ** 6);
    const rail = u => {
      const x = span * Math.sin(u * Math.PI * .5);
      const skin = arc(x / half);
      // Crown across the middle, valley at the belt and a high outside roll.
      const a = Math.abs(x / span);
      const padHeight = 29 - 11 * a * a + 42 * a ** 6 * (1 - a * a);
      const top = cushion ? skin + 3 + (padHeight - 3) * fullness : skin;
      return [x, top];
    };
    const top = Array.from({ length: 25 }, (_, i) => rail(i / 12 - 1));
    const bottom = top.map(([x, y]) => [x, cushion ? arc(x / half) - 1 : y - wall]);
    const lip = dir => {
      const [, y] = rail(1);
      return [.25, .5, .75].map(f => point(dir * (span + wall * .22 * Math.sin(Math.PI * f)), y - wall * (dir === 1 ? f : 1 - f)));
    };
    return [...top.map(q => point(...q)), ...lip(1), ...bottom.reverse().map(q => point(...q)), ...lip(-1)];
  }
  // Close each curved end across its gauge, never with a planar fan.
  for (const cushion of [false, true]) {
    const course = cushion ? path.slice(1, -3) : path;
    const rows = course.map((p, i) => {
      const rim = Math.min(i, course.length - 1 - i);
      return shellSection(p, cushion, [0, .73, .948][rim] ?? 1);
    });
    const material = cushion ? Z.SUEDE : Z.CARBON;
    // The bare shell's lip is 5 mm of tight turn beside 16 mm steps: weigh both sides alike there.
    loft(mesh, rows, material, .77, false, cushion ? undefined : bisector);
    for (const end of [0, rows.length - 1]) {
      const row = rows[end];
      const dir = end ? [0, 0, 1] : [-1, 0, 0];
      const pts = row.map(p => mesh.v(p.map(a => a / 1000), dir, material, .77));
      for (let i = 0; i < 24; i++) mesh.quad(pts[i], pts[i + 1], pts[52 - i - 1], pts[52 - i]);
      for (const [i, step] of [[24, 1], [0, -1]]) {
        const at = k => pts[(i + step * k + pts.length) % pts.length];
        for (let j = 1; j < 4; j++) mesh.tri(at(0), at(j), at(j + 1));
      }
    }
  }
  // Recessed shoulder belt guides, just below the helmet pad.
  const sleeve = (x, h, z) => [-56 + .29 * (h - 691) - z, w + x, h];
  for (const hand of [-1, 1]) {
    pad(mesh, sleeve, Z.CARBON, hand * 65, 690, 0, 73, 32, 23, 13, 6);
    pad(mesh, sleeve, Z.WEBBING, hand * 65, 690, 11.4, 57, 17, 2.2, 8, 1);
  }
  // The pads sit on a resilient base inside the shell.
  const bottom = (x, y, z) => [x, w + y, z];
  for (const hand of [-1, 1]) pad(mesh, bottom, Z.METAL, -282, 119 * hand, 231, 190, 30, 44, 7, 3);
}

// The harness as it lies in an empty seat. (Worn, it is the driver's own: people/gear.js.)
function restraint(mesh, w) {
  const front = (x, y, z) => [-z, w + x, y];
  const buckle = (x, y, z) => [-322 + y * .71 - z * .704, w + x, 316 + y * .704 + z * .71];
  for (const hand of [-1, 1]) {
    // The belt follows the back over the shoulder and turns around a
    // harness bar. Each end is trapped by the lap belt's cam lock.
    const web = stations([
      [82, 68, 699, 46, 90], [13, 66, 696, 46, 86], [-52, 65, 693, 46, 75],
      [-69, 65, 689, 46, 46], [-79, 65, 668, 46, 17], [-105, 70, 587, 46, 11], [-132, 74, 500, 46, 12],
      [-158, 78, 422, 46, 15], [-181, 80, 366, 46, 20], [-204, 79, 326, 46, 34],
      [-231, 73, 306, 46, 60], [-257, 56, 302, 42, 79], [-289, 29, 308, 34, 95],
      [-316, 13, 317, 29, 113],
    ], 3);
    loft(mesh, web.map(([s, width, h, span, tilt]) => {
      const t = tilt * Math.PI / 180;
      return rounded(width, 0, span, 3.4, 1.55, 2).map(([x, y]) =>
        [s - y * Math.cos(t), w + x * hand, h + y * Math.sin(t)]);
    }), Z.WEBBING, .92);
    const lap = stations([[-296, 166, 337], [-300, 138, 318], [-309, 94, 304], [-316, 47, 306], [-325, 12, 315]]);
    loft(mesh, lap.map(([s, x, h]) => rounded(0, 0, 46, 3.4, 1.5, 2).map(([u, v]) =>
      [s + .86 * u - .51 * v, w + hand * x, h + .51 * u + .86 * v])), Z.WEBBING);
    const adjuster = (x, y, z) => [-122 + .314 * y - .949 * z, w + hand * 73 + x, 532 + .949 * y + .314 * z];
    // Pierced alloy cheeks either side of the webbing, the bar it loops round, and the padded strap above.
    for (const x of [-27, 27]) {
      const cheek = (u, v, d) => adjuster(x + d, u, v);
      plate(mesh, cheek, Z.ALLOY, [[-31, 0], [-24, -3], [16, -3], [24, 1], [22, 7], [4, 13], [-12, 18], [-24, 14]], -1.6, 1.6, .6);
      for (const [u, v, r] of [[-20, 5.5, 4.4], [-6, 6, 3.6]]) turned(mesh, (a, b, d) => cheek(u + a, v + b, d), Z.TRIM, 0, 0, [[-1.9, r], [1.9, r]], 3);
    }
    turned(mesh, (a, b, d) => adjuster(d, 12 + a, 6 + b), Z.ALLOY, 0, 0, [[-29, 4.6], [29, 4.6]], 14);
    pad(mesh, adjuster, Z.ALLOY, 0, -24, 9, 51, 11, 4, 3, 1.3);
    pad(mesh, adjuster, Z.WEBBING, 0, -58, 2.6, 46, 58, 3, 3, 1);
    pad(mesh, adjuster, Z.WEBBING, 0, 14, 11, 44, 13, 3, 4, 1.2);
    pad(mesh, adjuster, Z.TRIM, 0, 74, 2.4, 60, 92, 9, 12, 3.4);
    pad(mesh, buckle, Z.ALLOY, 24 * hand, 0, 3, 19, 24, 4, 4, 1);
  }
  turned(mesh, buckle, Z.METAL, 0, 0, [[-6, 23], [4, 24], [9, 23], [10, 20]], 28);
  turned(mesh, buckle, Z.TOWSTRAP, 0, 0, [[9, 18], [13, 18], [15, 16]], 28);
  pad(mesh, buckle, Z.TRIM, 0, 0, 15, 28, 9, 5, 4, 1.6);
  pad(mesh, front, Z.CARBON, 0, 700, -59, 319, 45, 34, 13, 6);
}

function headSurround(mesh, w) {
  const face = (x, y, z) => [19 - z + .066 * (y - 799), w + x, y];
  pad(mesh, face, Z.CARBON, 0, 793, -21, 335, 229, 46, 61, 12, .77, 8);
  const foam = stations([
    // height, width, thickness, offset from the backing
    [703, 152, 29, 10], [707, 191, 44, 13], [724, 225, 59, 18],
    [765, 245, 68, 21], [827, 244, 69, 21], [871, 232, 65, 20],
    [894, 204, 54, 16], [911, 152, 37, 13], [916, 105, 22, 10], [917, 61, 12, 7],
  ], 3);
  loft(mesh, foam.map(([h, width, depth, offset]) =>
    Array.from({ length: 48 }, (_, i) => {
      const a = Math.PI * i / 24, x = Math.cos(a), z = Math.sin(a);
      const soft = v => Math.sign(v) * Math.abs(v) ** .66;
      return face(.5 * width * soft(x), h, offset + .5 * depth * soft(z));
    })), Z.SUEDE, .9);
  // The two upholstery seams follow the cushion in section, curving
  // around the crown together with the cloth.
  for (const hand of [-1, 1]) {
    const spine = foam.slice(1, -1).map(([h, width, depth, offset]) => {
      const a = 1.21, x = hand * .5 * width * Math.cos(a) ** .66;
      return face(x, h, offset + .5 * depth * Math.sin(a) ** .66 - .15);
    });
    const seam = spine.map((p, j) => {
      const tangent = vNorm(vSub(spine[Math.min(j + 1, spine.length - 1)], spine[Math.max(0, j - 1)]));
      const across = vNorm(vCross(tangent, [-1, 0, 0])), normal = vCross(across, tangent);
      return Array.from({ length: 8 }, (_, i) => {
        const t = i * Math.PI / 4;
        return vAdd(p, vAdd(vScale(across, .98 * Math.cos(t)), vScale(normal, .81 * Math.sin(t))));
      });
    });
    loft(mesh, seam, Z.SUEDE, .67);
  }
  // Either side: high beside the helmet, down a slope, then a long level shelf reaching past the visor.
  for (const hand of [-1, 1]) {
    const across = (offset, h, s) => [s, w + hand * offset, h], side = (x, y, z) => across(z, y, x);
    sideArm(mesh, across, 150, 17);
    for (const [s, h] of [[-382, 700], [-60, 716], [-6, 792], [34, 700]]) {
      turned(mesh, side, Z.METAL, s, h, [[164, 8], [170, 8], [170.8, 7]], 18);
      turned(mesh, side, Z.TRIM, s, h, [[169.6, 4.4], [171, 4.4]], 6);
    }
  }
}

// The profile the photographs give for the side of the surround: [aft, bottom, top].
const ARM = stations([
  [-436, 670, 720], [-428, 660, 737], [-402, 654, 743], [-340, 650, 744], [-262, 649, 745], [-196, 649, 747], [-168, 649, 754],
  [-128, 650, 782], [-88, 652, 815], [-66, 654, 829], [-44, 656, 833], [6, 660, 834], [48, 668, 830],
], 3);

// One carbon side plate, `thick` mm, standing `offset` from the seat's middle, with the suede inside and over it.
function sideArm(mesh, across, offset, thick) {
  loft(mesh, ARM.map(([s, lo, hi]) => rounded(offset + 8, (lo + hi) / 2, thick, hi - lo, 7, 4).map(([x, h]) => across(x, h, s))), Z.CARBON, .95);
  upholstery(mesh, across, offset);
}
// The suede covers the upper part of the inner face and rolls over the near half of the top edge. Below it, and along
// the outside of the edge, the carbon is bare.
function upholstery(mesh, across, offset) {
  const rows = ARM.slice(2, -3);
  loft(mesh, rows.map(([s, lo, hi], j) => {
    const end = Math.min(1, (Math.min(j, rows.length - 1 - j) + 1) / 4), soft = Math.sqrt(1 - (1 - end) ** 2);
    const cushion = 5 + 12 * soft, over = 2 + 3.5 * soft, foot = hi - 37 - .22 * (hi - lo);
    const inner = [[2, foot], [-cushion * .6, foot + .6], [-cushion * .92, foot + 5], [-cushion, foot + 13], [-cushion, (foot + hi) / 2], [-cushion, hi - 15],
      [-cushion * .9, hi - 6], [-cushion * .55, hi + over * .35], [-2, hi + over], [3, hi + over * .9], [6.4, hi + over * .3], [6.4, hi - 3], [2, hi - 4]];
    return inner.map(([x, h]) => across(offset + x, h, s));
  }), Z.SUEDE, .95);
}

// Between the seats: the box both inboard plates stand on, level with their front shelves and trimmed on top. It runs from
// the front of the driver's plate to the back of the passenger's.
function addCentreRestraint(mesh) {
  const low = ([s]) => [s, 652, 736], front = ARM.filter(([s]) => s < -190), back = ARM.at(-1)[0] + STAGGER;
  const rows = [...front.map(low), ...Array.from({ length: 12 }, (_, i) => low([-180 + (back + 180) * i / 11]))];
  loft(mesh, rows.map(([s, lo, hi]) => rounded(0, (lo + hi) / 2, 78, hi - lo, 6, 4).map(([x, h]) => [s, x, h])), Z.CARBON, .9);
  const trim = rows.slice(2, -1);
  loft(mesh, trim.map(([s, , hi], j) => {
    const end = Math.min(1, (Math.min(j, trim.length - 1 - j) + 1) / 3), t = 4 + 5 * Math.sqrt(1 - (1 - end) ** 2);
    return rounded(0, hi + t / 2 - 2, 72, t + 4, 4, 4).map(([x, h]) => [s, x, h]);
  }), Z.SUEDE, .9);
}

// w: the seat's middle; aft: how far behind the driver's place it stands. Returns the vertices of its belts.
function addSeat(mesh, w, aft = 0) {
  const start = mesh.vertexCount;
  seatShell(mesh, w);
  const first = mesh.vertexCount;
  restraint(mesh, w);
  const belt = { first, count: mesh.vertexCount - first };
  headSurround(mesh, w);
  for (let v = start; v < mesh.vertexCount; v++) mesh.p[v * 3 + 2] += aft / 1000;
  return belt;
}

export { STAGGER, addSeat, addCentreRestraint };
