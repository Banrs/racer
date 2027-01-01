// Index rendered barrier segments after clipping folds and openings.
// The 4 m margin covers a 6 m probe spacing plus the camera radius.
import { smoothstep } from '../../core/math.js';

// Twice range times the extra path length over a ridge (FHWA, Noise
// Barrier Design Handbook section 3.3). Keep the signed gap below grazing for
// the audio crossfade. t is the fraction along the direct line.
function obstruction(t, h, dy, distance) {
  if (h <= 0) return h;
  const a = t*distance, b = distance-a;
  const path = Math.sqrt(Math.max(0, a*a+h*(2*t*dy+h))) + Math.sqrt(Math.max(0, b*b+h*(h-2*(1-t)*dy)));
  return Math.max(0, 2*distance*(path-distance));
}

const cell = (x,z) => Math.floor(x/8)*65536 + Math.floor(z/8);

class SightLines {
  constructor() { this.grid = new Map(); }

  add(a, b, top, solid) {
    const dx = b.x-a.x, dz = b.z-a.z, length = Math.hypot(dx, dz);
    if (length < 1e-5 || !top) return;
    const edge = { x: a.x, y: a.y, z: a.z, dx, dy: b.y-a.y, dz, length, top, solid };
    for (let x = Math.floor((Math.min(a.x,b.x)-4)/8); x <= Math.floor((Math.max(a.x,b.x)+4)/8); x++) {
      for (let z = Math.floor((Math.min(a.z,b.z)-4)/8); z <= Math.floor((Math.max(a.z,b.z)+4)/8); z++) {
        const key = x*65536+z;
        if (!this.grid.has(key)) this.grid.set(key, []);
        this.grid.get(key).push(edge);
      }
    }
  }

  // Return the fraction to retract the camera, or (when given the sound
  // path length) the strongest edge diffraction term for screening().
  trace(x, y, z, dx, dy, dz, distance = 0) {
    const steps = Math.ceil(Math.max(Math.abs(dx),Math.abs(dz))/6);
    let best = distance ? -0.25 : 0;
    for (let i = 0; i < steps; i++) {
      const mid = (i+0.5)/steps, edges = this.grid.get(cell(x+mid*dx, z+mid*dz));
      if (!edges) continue;
      for (const e of edges) {
        const det = dx*e.dz-dz*e.dx;
        if (Math.abs(det) < 1e-7) continue;
        const rx = e.x-x, rz = e.z-z;
        const t = (rx*e.dz-rz*e.dx)/det;
        if (t <= 0) continue;
        const u = (rx*dz-rz*dx)/det;
        if (distance) {
          if (t >= 1 || u < 0 || u > 1 || !e.solid) continue;
          const h = e.y+u*e.dy+e.solid-y-t*dy;
          if (h < -0.25 || h > e.solid+0.5) continue;
          best = Math.max(best, obstruction(t, h, dy, distance));
        } else {
          // Sweep a 48 cm probe and taper the response at gates.
          const reach = t-0.48*e.length/Math.abs(det);
          if (reach >= 1-best) continue;
          const entry = Math.max(0,reach), exit = Math.min(1,t);
          const rate = (dx*e.dx+dz*e.dz)/(e.length*e.length);
          const a = u+(entry-t)*rate, b = u+(exit-t)*rate;
          const off = Math.max(0,-Math.max(a,b),Math.min(a,b)-1)*e.length;
          if (off > 0.8) continue;
          const h = e.y+Math.max(0,Math.min(1,b))*e.dy+e.top-y-exit*dy;
          if (h <= -0.35 || h > e.top+0.5) continue;
          const weight = smoothstep(0.8,0.25,off)*smoothstep(-0.35,-0.08,h);
          best = Math.max(best, Math.min(0.9,1-reach)*weight);
        }
      }
    }
    return best;
  }
}

export { SightLines, obstruction };
