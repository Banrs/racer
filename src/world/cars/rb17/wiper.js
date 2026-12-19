// Coordinates about the cowl spindle. The blade has a rigid arm, a knuckle
// above the rubber and a flexible backing strip of constant arc length.
import { PKG } from './package.js';

const RUBBER_HEEL = -1.470, RUBBER_TIP = -0.866;
const JOINT_HEIGHT = .022; // clip centre, measured along the local glass normal

function makeWiper(screen) {
  const pivot = [0, .647, -1.607], s = .38, c = Math.sqrt(1 - s*s);
  // The studio plates locate the cowl and parked tip. The selected
  // 64° sweep is stop to stop, symmetric about the centre park.
  const axis = [0, c, -s], max = 32 * Math.PI / 180;
  const start = -1.474, count = 25, step = (RUBBER_TIP - start) / (count - 1), cols = 33;
  const heel = (RUBBER_HEEL - start) / step;
  const pin = Math.round((-1.15 - start) / step), table = [], arms = [], yaw = [], reach = [];
  // Store the centre and pitch of each section in the original mesh.
  const sections = Array.from({ length: count }, (_, j) => {
    const { h, n } = screen(start + step*j, 0);
    return [h, Math.atan2(-n[0], n[2])];
  });
  const rest = sections.map(([h], j) => {
    const z = start + step*j - pivot[2], y = h - pivot[1];
    return [c*z + s*y, c*y - s*z];
  });
  const mount = Math.asin(s) - sections[pin][1];
  const pinR = rest[pin][0] + Math.sin(mount)*JOINT_HEIGHT;
  const pinH = rest[pin][1] + Math.cos(mount)*JOINT_HEIGHT;
  const armLength = Math.hypot(pinR, pinH);
  for (let i = 0; i < cols; i++) {
    const a = max * i / (cols - 1), sa = Math.sin(a), ca = Math.cos(a);
    const path = [];
    // Express the normal in the rotating frame. Unpitching the parked
    // section then applying this roll and pitch maps its UP axis onto the
    // actual canopy normal, preserving both thickness and width.
    function frame(u, q) {
      const z = pivot[2] + c*u*ca - s*q, y = pivot[1] + s*u*ca + c*q;
      const { h, n: [nz, nx, ny] } = screen(z, u*sa);
      const x = nx*ca - (s*ny + c*nz)*sa;
      const b = nx*sa + (s*ny + c*nz)*ca, e = c*ny - s*nz;
      const pitch = Math.atan2(s*e - c*b, c*e + s*b);
      return { gap: h-y, pitch, roll: Math.asin(Math.max(-1, Math.min(1, x))) };
    }
    // The raised joint rolls with the blade. Solve the arm length to
    // that joint, including the small lateral offset induced by roll.
    let u = rest[pin][0], q = rest[pin][1], dx, dr, dh;
    for (let k = 0; k < 14; k++) {
      const { gap, pitch, roll } = frame(u, q);
      q += .8*gap;
      dx = JOINT_HEIGHT * Math.sin(roll);
      const up = JOINT_HEIGHT * Math.cos(roll);
      const tilt = Math.asin(s) - pitch;
      dr = up * Math.sin(tilt);
      dh = up * Math.cos(tilt);
      u = Math.sqrt(armLength**2 - dx**2 - (q+dh)**2) - dr;
    }
    path[pin] = [u, q];
    arms.push(i ? Math.atan2(pinH, pinR) - Math.atan2(q+dh, Math.hypot(u+dr, dx)) : 0);
    yaw.push(i ? Math.atan2(dx, u+dr) : 0);

    // Trace in both directions from the joint. Each section must reach
    // the surface and retain its distance from the previous one.
    for (const d of [-1, 1]) {
      for (let j = pin + d; j >= 0 && j < count; j += d) {
        const [r, h] = rest[j], [r0, h0] = rest[j-d], [pr, ph] = path[j-d];
        const len2 = (r-r0)**2 + (h-h0)**2;
        q = h;
        for (let k = 0; k < 10; k++) {
          u = pr + d * Math.sqrt(Math.max(0, len2 - (q-ph)**2));
          q += .8 * frame(u, q).gap;
        }
        path[j] = [u, q];
      }
    }
    reach.push([path[0][0] + heel * (path[1][0] - path[0][0]), path[count - 1][0]]);
    for (let j = 0; j < count; j++) {
      const [r, h] = path[j], dr = r - rest[j][0], dh = h - rest[j][1];
      const { pitch, roll } = frame(r, h);
      table.push([c*dr-s*dh, s*dr+c*dh, pitch-sections[j][1], roll].map(x => i ? +x.toFixed(7) : 0));
    }
  }
  const joint = [0, sections[pin][0] + JOINT_HEIGHT*Math.cos(sections[pin][1]),
    start + step*pin - JOINT_HEIGHT*Math.sin(sections[pin][1])];
  return { pivot, axis, max, start, step, count, cols, joint, sections, table, arms, yaw, reach,
    arm: PKG.PART.WIPER_ARM, blade: PKG.PART.WIPER_BLADE };
}

export { makeWiper, RUBBER_HEEL, RUBBER_TIP };
