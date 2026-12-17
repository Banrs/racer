// Coordinates about the cowl spindle. The arm pivots on its pin, but a flat
// rotation of the rubber would lift it off the double-curved windscreen.
// Trace the blade in the swept plane, preserving the length between sections.
import { PKG } from './package.js';

function makeWiper(screen) {
  const pivot = [0, .647, -1.607], s = .38, c = Math.sqrt(1 - s*s);
  // Estimated envelope. At full travel the tip clears the driver sightline
  // at eye height. Only the centre park is documented by the studio views.
  const axis = [0, c, -s], max = 26 * Math.PI / 180;
  const start = -1.474, count = 25, step = (-.866 - start) / (count - 1), cols = 9;
  const pin = Math.round((-1.15 - start) / step), table = [], arms = [];
  const rest = Array.from({ length: count }, (_, j) => {
    const z = start + step*j, y = screen(z, 0).h - pivot[1];
    return [c*(z - pivot[2]) + s*y, c*y - s*(z - pivot[2])];
  });
  for (let i = 0; i < cols; i++) {
    const a = max * i / (cols - 1), sa = Math.sin(a), ca = Math.cos(a);
    const path = [];
    function contact(j, ref, r0, h0) {
      const [r, h] = rest[j], len = Math.hypot(r - r0, h - h0);
      const [pr, ph] = path[ref] || [0, 0];
      let q = h, u = r;
      for (let k = 0; k < 9; k++) {
        u = pr + Math.sign(r-r0) * Math.sqrt(Math.max(0, len*len - (q-ph)**2));
        const z = pivot[2] + c*u*ca - s*q, y = pivot[1] + s*u*ca + c*q;
        q += .8 * (screen(z, u*sa).h - y);
      }
      path[j] = [u, q];
    }
    contact(pin, -1, 0, 0);
    for (const d of [-1, 1]) {
      for (let j = pin + d; j >= 0 && j < count; j += d) contact(j, j-d, ...rest[j-d]);
    }
    const pitch = ([r, h], [u, q] = [0, 0]) => Math.atan2(h-q, r-u);
    arms.push(i ? pitch(rest[pin]) - pitch(path[pin]) : 0);
    for (let j = 0; j < count; j++) {
      const tangent = p => pitch(p[Math.min(count-1,j+1)], p[Math.max(0,j-1)]);
      const dr = path[j][0] - rest[j][0], dh = path[j][1] - rest[j][1];
      // Project the lateral edge into the screen tangent plane. In the
      // rotating frame its slope is -Nx/Ny. Mirror only this odd component.
      const [u, q] = path[j];
      const [nz, nx, ny] = screen(pivot[2] + c*u*ca - s*q, u*sa).n;
      const cross = nx*ca - (s*ny + c*nz)*sa;
      const up = nx*s*sa + ny*(c*c + s*s*ca) + nz*s*c*(ca-1);
      table.push([c*dr-s*dh, s*dr+c*dh, tangent(rest)-tangent(path), -cross/up]
        .map(x => i ? +x.toFixed(7) : 0));
    }
  }
  return { pivot, axis, max, start, step, count, cols, table, arms, arm: PKG.PART.WIPER_ARM, blade: PKG.PART.WIPER_BLADE };
}

export { makeWiper };
