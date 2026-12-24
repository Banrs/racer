// The hot gas behind each car's exhausts. It bends the light that passes through it: air at 800 K has a refractive index
// 1.7e-4 below that of the air around it, and light crossing ten or so eddies of such gas leaves it a few thousandths of a
// radian off its course, a few pixels of a chase view. A plume is a cone in the world, so it stands in front of
// what is behind it and behind what is in front of it.
import { gpu, uniformBuffer } from '../gpu/device.js';
import { quat, saturate, smoothstep } from '../core/math.js';

const MAX_PLUMES = 8, REACH = 45;          // (m: beyond it the bend is less than a pixel)
const WARM = 0.35, FULL = 0.012;          // s to heat up or cool down; rad at full load
const PIPE = 0.07;                         // (m, the radius of an exhaust)
const LOOP = 300;                          // (s: the eddies' clock starts again, so that it stays exact)

const wgslHeat = (at, depthAt) => /* wgsl */`
// pipe: where the gas leaves the pipe (metres off the camera), its radius there. along: to the end of the plume, its bend (rad)
struct Heat { head: vec4f, plume: array<vec4f, ${2 * MAX_PLUMES}> }
@group(0) @binding(${at}) var<uniform> heat: Heat;
@group(0) @binding(${depthAt}) var heatDepth: texture_depth_2d;
// How far the gas shifts what is seen at a screen uv.
fn heatBend(uv: vec2f) -> vec2f {
  let ndc = uvToNdc(uv);
  let ray = normalize(view.camRight.xyz * ndc.x * view.misc.x + view.camUp.xyz * ndc.y * view.misc.y + view.camFwd.xyz);
  var bend = vec2f(0.0); var nearest = 1e9;
  for (var i = 0; i < i32(heat.head.x); i++) {
    let pipe = heat.plume[2 * i]; let along = heat.plume[2 * i + 1];
    // the closest the ray comes to the axis of the plume
    let L2 = dot(along.xyz, along.xyz); let b = dot(along.xyz, ray);
    let s = sat((dot(pipe.xyz, ray) * b - dot(pipe.xyz, along.xyz)) / max(L2 - b * b, 1e-4));
    let q = pipe.xyz + along.xyz * s; let t = dot(q, ray);
    if (t < 0.3) { continue; }
    let len = sqrt(L2);
    let wide = pipe.w + 0.16 * s * len;                      // (a free jet opens by about a sixth of its length)
    let off = q - ray * t;
    let edge = dot(off, off) / (wide * wide);
    if (edge > 3.0) { continue; }
    // the gas mixes with the air and cools on its way, and shimmers in eddies about as wide as the plume is there
    let turn = along.w * exp(-1.6 * edge) * (1.0 - s) * (1.0 - s) * smoothstep(0.0, 0.04, s + 0.02);
    let side = dot(off, normalize(cross(along.xyz, ray) + vec3f(1e-5)));
    let eddy = 0.45 * wide;
    let at = vec2f(s * len, side) / eddy; let k = heat.head.y;
    let wave = vec2f(vnoise2(at + vec2f(-9.0 * k, 1.7 * k)), vnoise2(at.yx * 1.13 + vec2f(2.3 * k, 31.0 - 8.0 * k)))
      + 0.5 * vec2f(vnoise2(at * 2.1 + vec2f(-15.0 * k, 5.0)), vnoise2(at.yx * 2.2 + vec2f(7.0, -14.0 * k))) - 0.75;
    bend += wave * (2.0 * turn); nearest = min(nearest, t * dot(ray, view.camFwd.xyz));
  }
  if (all(bend == vec2f(0.0))) { return bend; }
  // Light bent at the gas has come only the last part of its way to the eye on the new course: something close behind the
  // plume hardly moves, something far off by the whole angle, and something in front of it not at all.
  let end = vec2i(view.size.xy) - 1;
  let share = sat(1.0 - nearest * textureLoad(heatDepth, clamp(vec2i(uv * view.size.xy), vec2i(0), end), 0) / view.camRight.w);
  let shift = bend * share * 0.5 / view.misc.xy;
  let past = view.camRight.w > nearest * textureLoad(heatDepth, clamp(vec2i((uv + shift) * view.size.xy), vec2i(0), end), 0);
  return select(vec2f(0.0), shift, past);
}`;

class Heat {
  constructor() {
    this.data = new Float32Array(4 + 8 * MAX_PLUMES);
    this.ubo = uniformBuffer('heat', this.data.byteLength);
    this.on = true;
    this._plumes = []; this._count = 0;     // this frame's, in the world: [x, y, z, then the end's x, y, z, bend, distance]
    this._warm = [];                        // per car: how hot its exhaust runs, 0 idle to 1 full load
    this._near = []; this._at = [0, 0, 0]; this._sent = -1;
  }
  // pose: the car as drawn; load: throttle times engine speed, 0 to 1; speed in m/s.
  car(i, pose, exhausts, load, speed, dt) {
    const w = this._warm[i] = (this._warm[i] ?? 0) + (saturate(load) - (this._warm[i] ?? 0)) * (1 - Math.exp(-dt / WARM));
    if (!this.on || !exhausts) return;
    // At a standstill the gas drifts out and rises; under way the jet runs straight aft. Past some 40 m/s its eddies cross
    // their own width many times in one exposure of a camera and average out: hardly any ripple is left to see.
    const v = saturate(Math.abs(speed) / 12), len = 0.7 + 2.9 * w * (0.4 + 0.6 * v), rise = 0.55 * (1 - v) * (1 - 0.6 * w);
    const bend = FULL * (0.35 + 0.65 * w) * (1 - 0.9 * smoothstep(8, 45, Math.abs(speed)));
    for (const a of exhausts) {
      const g = this._plumes[this._count] ||= new Float64Array(8), p = this._at; this._count++;
      quat.point(p, pose.pos, pose.quat, a); g[0] = p[0]; g[1] = p[1]; g[2] = p[2];
      quat.point(p, pose.pos, pose.quat, [a[0], a[1] + rise * len, a[2] + len]); g[3] = p[0]; g[4] = p[1]; g[5] = p[2]; g[6] = bend;
    }
  }
  // Once a frame, from where the picture is taken; the plumes are given anew every frame.
  commit(x, y, z, time) {
    const d = this.data, near = this._near; near.length = 0;
    for (let k = 0; k < this._count && this.on; k++) {
      const g = this._plumes[k];
      g[7] = Math.hypot(g[0] - x, g[1] - y, g[2] - z);
      if (g[7] < REACH) near.push(g);
    }
    // (a full grid has more of them than there is room for: the nearest)
    if (near.length > MAX_PLUMES) { near.sort((a, b) => a[7] - b[7]); near.length = MAX_PLUMES; }
    const n = near.length;
    for (let k = 0; k < n; k++) {
      const g = near[k], o = 4 + 8 * k;
      d[o] = g[0] - x; d[o + 1] = g[1] - y; d[o + 2] = g[2] - z; d[o + 3] = PIPE;
      d[o + 4] = g[3] - g[0]; d[o + 5] = g[4] - g[1]; d[o + 6] = g[5] - g[2]; d[o + 7] = g[6];
    }
    this._count = 0;
    if (!n && !this._sent) return;
    d[0] = n; d[1] = time % LOOP;
    gpu.device.queue.writeBuffer(this.ubo, 0, d, 0, 4 + 8 * n); this._sent = n;
  }
}

export { MAX_PLUMES, wgslHeat, Heat };
