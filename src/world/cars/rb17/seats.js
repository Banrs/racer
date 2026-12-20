// Reclined shells, restraints and a separate lateral head surround.
// The head surround uses the stepped carbon profile and blue upholstery
// visible in SI202607090400. The lower seat and belt runs are estimates.
import { ZONE as Z } from '../../carslot.js';
import { CarMesh, vAdd, vCross, vNorm, vScale, vSub } from './cad.js';
import { loft, pad, turned, rounded, stations } from './cabinForms.js';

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
    loft(mesh, rows, material, .77, false);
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

function restraint(mesh, w, latched = false) {
  const front = (x, y, z) => [-z, w + x, y];
  const buckle = latched ? (x, y, z) => [-392 + y * .71 - z * .704, w + x, 491 + y * .704 + z * .71] :
    (x, y, z) => [-322 + y * .71 - z * .704, w + x, 316 + y * .704 + z * .71];
  for (const hand of [-1, 1]) {
    // The belt follows the back over the shoulder and turns around a
    // harness bar. Each end is trapped by the lap belt's cam lock.
    // Same cross-sections, over the shoulders, chest and lap of the
    // seated figure. Keep the bar end still as the webbing pays out.
    const web = stations(latched ? [
      [82, 68, 699, 46, 90], [13, 66, 696, 46, 86], [-52, 65, 693, 46, 90],
      [-123, 65, 700, 46, 94], [-188, 65, 702, 46, 83], [-251, 70, 684, 46, 63],
      [-294, 74, 648, 46, 35], [-315, 78, 611, 46, 19], [-324, 80, 577, 46, 6],
      [-326, 79, 547, 46, 1], [-327, 73, 513, 46, 9], [-338, 56, 492, 42, 49],
      [-368, 29, 485, 34, 90], [-391, 13, 491, 29, 107],
    ] : [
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
    const lap = stations(latched ? [[-296, 166, 337], [-327, 138, 431], [-365, 94, 483], [-387, 47, 489], [-392, 12, 491]] :
      [[-296, 166, 337], [-300, 138, 318], [-309, 94, 304], [-316, 47, 306], [-325, 12, 315]]);
    loft(mesh, lap.map(([s, x, h]) => rounded(0, 0, 46, 3.4, 1.5, 2).map(([u, v]) =>
      [s + .86 * u - .51 * v, w + hand * x, h + .51 * u + .86 * v])), Z.WEBBING);
    const adjuster = latched ? (x, y, z) => [-326 + .038 * y - .999 * z, w + hand * 73 + x, 558 + .999 * y + .038 * z] :
      (x, y, z) => [-122 + .314 * y - .949 * z, w + hand * 73 + x, 532 + .949 * y + .314 * z];
    pad(mesh, adjuster, Z.METAL, 0, 0, 1, 56, 42, 8, 7, 2);
    pad(mesh, adjuster, Z.WEBBING, 0, 0, 5, 43, 36, 3, 3, 1);
    for (const y of [-14, 14]) pad(mesh, adjuster, Z.ALLOY, 0, y, 6, 49, 7, 5, 3, 1.4);
    pad(mesh, adjuster, Z.TRIM, 0, -48, 2, 40, 68, 4, 4, 1);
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
  // Slightly domed upper corners, high behind the helmet, then a short
  // drop before the forward shelf. The upright is part of the backing.
  const wings = stations([
    [-246, 664, 722, 166, 17], [-241, 657, 730, 166, 28], [-226, 652, 733, 165, 34],
    [-149, 649, 735, 163, 37], [-123, 649, 737, 161, 39], [-104, 650, 744, 160, 40],
    [-74, 654, 773, 158, 41], [-41, 660, 810, 156, 43], [-23, 665, 822, 154, 45],
    [-7, 668, 824, 153, 46], [23, 673, 824, 150, 47], [48, 678, 813, 148, 48],
  ], 3);
  for (const hand of [-1, 1]) {
    loft(mesh, wings.map(([s, lo, hi, offset, th]) =>
      rounded(offset, (lo + hi) / 2, th, hi - lo, 9).map(([x, y]) => [s, w + hand * x, y])), Z.CARBON);
    loft(mesh, wings.slice(4, -4).map(([s, lo, hi, offset, th]) =>
      rounded(offset - th / 2 - 7, (lo + hi) / 2 - 3, 22, hi - lo - 20, 10).map(([x, y]) =>
        [s, w + hand * x, y])), Z.SUEDE);
    const side = (x, y, z) => [x, w + hand * z, y];
    for (const [s, h, z] of [[-213, 704, 182], [-15, 798, 176], [13, 701, 175]]) {
      turned(mesh, side, Z.METAL, s, h, [[z - 3, 7], [z + 1.5, 7], [z + 2, 6]], 16);
      turned(mesh, side, Z.TRIM, s, h, [[z + 1, 3.4], [z + 2.1, 3.4]], 6);
    }
  }
}

// A motion target for the existing belt vertices only. All sections
// retain their lateral coordinate, leaving just lift, reach and a
// rotation of the normal about the width axis to blend in the shader.
function beltMotion(mesh, w, first) {
  const worn = new CarMesh();
  restraint(worn, w, true);
  const count = mesh.vertexCount - first;
  if (worn.vertexCount !== count) throw new Error('Harness pose has mismatched sections');
  const motion = new Float32Array(count * 3);
  for (let i = 0, j = first * 3; i < motion.length; i += 3, j += 3) {
    const a = mesh.n[j + 1], b = mesh.n[j + 2], c = worn.n[i + 1], d = worn.n[i + 2];
    motion[i] = worn.p[i + 1] - mesh.p[j + 1];
    motion[i + 1] = worn.p[i + 2] - mesh.p[j + 2];
    motion[i + 2] = Math.atan2(a * d - b * c, a * c + b * d);
  }
  return { first, count, motion };
}

function addSeat(mesh, w) {
  const who = w < 0 ? 'Driver' : 'Passenger';
  mesh.label(who + ' bucket');
  seatShell(mesh, w);
  mesh.label(who + ' harness');
  const first = mesh.vertexCount;
  restraint(mesh, w);
  const belt = w < 0 ? beltMotion(mesh, w, first) : null;
  mesh.label(who + ' head surround');
  headSurround(mesh, w);
  return belt;
}

export { addSeat };
