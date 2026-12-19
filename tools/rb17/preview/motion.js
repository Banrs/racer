// Pose tagged runs in place so wireframe, cut planes, picking and the lit mesh
// all see the same positions. Always start from the generator's bind pose.
function bindMotion(THREE, rig, mesh, object, tags) {
  const { position, normal } = mesh.geometry.attributes;
  const V = THREE.Vector3, M = THREE.Matrix4;
  const p = new V(), n = new V(), transforms = [];
  const rotate = (axis, pivot, angle) => {
    const origin = new V(...pivot), m = new M().makeRotationAxis(new V(...axis).normalize(), angle);
    return m.setPosition(origin.clone().sub(origin.applyMatrix4(m)));
  };
  function register(part, channels, prepare) {
    const runs = [];
    for (let i = 0; i < position.count;) {
      if (part && tags[i] !== part) { i++; continue; }
      const start = i;
      do { i++; } while (i < position.count && (!part || tags[i] === part));
      const rest = attr => attr.array.slice(3 * start, 3 * i);
      runs.push({ start, points: rest(position), normals: rest(normal) });
    }
    if (runs.length) transforms.push({ channels, runs, prepare });
  }

  if (object.hub) {
    const { hub, camber } = object, corner = object.name.slice(-2), front = corner[0] === 'F';
    const comp = 'comp' + corner, axle = [Math.cos(camber), -Math.sign(hub[0]) * Math.sin(camber), 0];
    register(0, front ? ['distance', 'steer', comp] : ['distance', comp], pose => {
      const roll = rotate(axle, hub, -pose.distance / hub[1]);
      if (front) roll.premultiply(rotate([0,1,0], hub, -pose.steer));
      return () => {
        p.applyMatrix4(roll);
        n.transformDirection(roll);
        // The contact patch belongs at the road, even as the rubber rotates.
        if (p.y < .002) {
          const t = Math.max(0, (p.y + .002) * 250);
          p.y = .002 * t * t;
          n.set(n.x*t, n.y, n.z*t).normalize();
        }
        p.y += pose[comp];
      };
    });
  } else if (tags) {
    const w = rig.wiper;
    for (const part of new Set(tags)) {
      if (!part) continue;
      if (part === w.arm || part === w.blade) {
        register(part, ['wiper'], pose => {
          // Quadratic across the sweep, piecewise linear along the blade.
          const v = Math.abs(pose.wiper) * (w.cols-1);
          const row = Math.max(1, Math.min(w.cols-2, Math.round(v))), t = v-row;
          const sample = (a, m, b) => m + .5*t*((b-a) + t*(a-2*m+b));
          const yaw = part === w.arm ? Math.sign(pose.wiper) * sample(w.yaw[row-1], w.yaw[row], w.yaw[row+1]) : 0;
          const turn = rotate(w.axis, w.pivot, pose.wiper * w.max + yaw);
          if (part === w.arm) {
            turn.multiply(rotate([1,0,0], w.pivot, sample(w.arms[row-1], w.arms[row], w.arms[row+1])));
          }
          const path = part === w.blade && Array.from({ length: w.count }, (_, j) => {
            const i = row*w.count + j;
            return w.table[i].map((m,k) => sample(w.table[i-w.count][k], m, w.table[i+w.count][k]));
          });
          const x = new V(1, 0, 0), z = new V(0, 0, 1), origin = new V();
          return () => {
            if (part === w.blade && pose.wiper !== 0) {
              const station = z => Math.min(w.count-1, Math.max(0, (z-w.start)/w.step));
              const guess = station(p.z), g = Math.min(w.count-2, Math.floor(guess)), f0 = guess - g;
              const h = w.sections[g][0]*(1-f0) + w.sections[g+1][0]*f0;
              const angle = w.sections[g][1]*(1-f0) + w.sections[g+1][1]*f0;
              const u = station(p.z + (p.y-h)*.5*Math.sin(2*angle));
              const j = Math.min(w.count-2, Math.floor(u)), f = u-j, a = path[j], b = path[j+1];
              const sec = w.sections[j], end = w.sections[j+1];
              const pitch = sec[1]*(1-f) + end[1]*f;
              const roll = -Math.sign(pose.wiper) * (a[3]*(1-f) + b[3]*f);
              const tilt = -pitch - a[2]*(1-f) - b[2]*f;
              origin.set(0, sec[0]*(1-f) + end[0]*f, w.start+w.step*u);
              p.sub(origin).applyAxisAngle(x, pitch).applyAxisAngle(z, roll).applyAxisAngle(x, tilt).add(origin);
              p.z += a[0]*(1-f) + b[0]*f;
              p.y += a[1]*(1-f) + b[1]*f;
              n.applyAxisAngle(x, pitch).applyAxisAngle(z, roll).applyAxisAngle(x, tilt);
            }
            p.applyMatrix4(turn);
            n.transformDirection(turn);
          };
        });
        continue;
      }
      const arts = rig.articulations.filter(a => a.part === part);
      if (!arts.length) throw new Error('No actuator for ' + object.name + ' part ' + part);
      register(part, arts.map(a => a.channel), pose => {
        const rigid = new M(), slides = [];
        for (const a of arts) {
          const t = pose[a.channel];
          if (a.angle) {
            rigid.premultiply(rotate(a.axis, a.pivot, a.angle[0]*(1-t) + a.angle[1]*t));
          } else {
            const d = new V(...a.offset).multiplyScalar(t ** (a.power || 1));
            if (!a.from) { rigid.premultiply(new M().makeTranslation(d)); continue; }
            const g = new V(...a.to).sub(new V(...a.from));
            g.divideScalar(g.lengthSq());
            slides.push({ d, g, off: g.dot(new V(...a.from)), scale: 1/Math.max(.1, 1 + d.dot(g)) });
          }
        }
        return () => {
          for (const { d, g, off, scale } of slides) {
            const f = p.dot(g) - off;
            p.addScaledVector(d, Math.min(1, Math.max(0, f)));
            if (f > 0 && f < 1) n.addScaledVector(g, -d.dot(n)*scale).normalize();
          }
          p.applyMatrix4(rigid);
          n.transformDirection(rigid);
        };
      });
    }
  }

  let previous;
  return pose => {
    let low = Infinity, high = 0;
    for (const { channels, runs, prepare } of transforms) {
      if (previous && channels.every(k => previous[k] === pose[k])) continue;
      const transform = prepare(pose);
      for (const { start, points, normals } of runs) {
        for (let i = 0, j = start * 3; i < points.length; i += 3, j += 3) {
          p.fromArray(points, i);
          n.fromArray(normals, i);
          transform();
          p.toArray(position.array, j);
          n.toArray(normal.array, j);
        }
        low = Math.min(low, start * 3);
        high = Math.max(high, start * 3 + points.length);
      }
    }
    if (!high) return false;
    previous = pose;
    for (const attr of [position, normal]) {
      attr.addUpdateRange(low, high-low);
      attr.needsUpdate = true;
    }
    mesh.geometry.computeBoundingSphere();
    mesh.geometry.computeBoundingBox();
    return true;
  };
}

export { bindMotion };
