// Rain: the falling water itself, drawn in the transparent pass.
// Nothing is simulated on the CPU. Every drop has a fixed place in a box that travels with the camera; it falls and
// blows through the box and re-enters on the far side, so the air around the camera is always full. A drop is drawn as
// the streak it leaves during the exposure of a frame, seen from the moving camera: short and steep at rest, long
// and almost level at racing speed, when the rain comes straight at the lens.
// A streak is a lens, not a surface: it shows a compressed view of the sky around it, so it is lit by the sky light
// and by every lamp it passes (the cones of the headlamps and the floodlights fill with bright streaks at night), and
// it covers only a little of what is behind it. Two layers: close drops, and a thinner veil further out.
import { gpu, shader, renderPipeline, uniformBuffer, bindGroup, sampler } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF, transparentTargets, DEPTH_READ } from './common.js';
import { WGSL_LIGHTS } from './lights.js';

const NEAR = 14000, FAR = 12000;          // drops per layer at full intensity
const R_NEAR = 7, R_FAR = 26;           // half size of each layer's box (m)

const CODE = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
struct RainU {
  fall: vec4f,     // xyz = velocity of the rain in the world (m/s: the wind and the fall), w = intensity 0..1
  cam: vec4f,      // xyz = velocity of the camera (m/s), w = exposure time of a streak (s)
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var irrCube: texture_cube<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var<uniform> lightU: LightU;
@group(0) @binding(4) var<storage, read> staticLights: array<Light>;
@group(0) @binding(5) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(6) var<uniform> ru: RainU;
${WGSL_LIGHTS}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) col: vec3f,          // radiance of the streak (nits)
  @location(2) a: f32,              // how much of the pixel the streak covers at its centre
  @location(3) vel: vec2f,          // screen-space motion (uv units) for the temporal filter
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f }

fn rh(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn rf(n: u32) -> f32 { return f32(rh(n)) / 4294967296.0; }

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(-1.0, 1.0, id == 2u || id == 4u || id == 5u));
  let far = ii >= ${NEAR}u;
  let R = select(${R_NEAR.toFixed(1)}, ${R_FAR.toFixed(1)}, far);
  let h = vec3f(rf(ii * 4u), rf(ii * 4u + 1u), rf(ii * 4u + 2u));
  let k = rf(ii * 4u + 3u);
  // big drops fall faster than small ones
  let v = ru.fall.xyz * vec3f(1.0, 0.8 + 0.4 * k, 1.0);
  let t = view.camPos.w;
  let rel = fract((h * (2.0 * R) + v * t - view.camPos.xyz) / (2.0 * R)) * (2.0 * R) - R;
  let pc = view.camPos.xyz + rel;
  let dist = length(rel);
  let toCam = -rel / max(dist, 1e-3);
  // the streak: the path of the drop relative to the camera during the exposure
  let d = (v - ru.cam.xyz) * ru.cam.w;
  let len = max(length(d), 0.02);
  let axis = d / len;
  let side = normalize(cross(axis, toCam) + vec3f(1e-5, 0.0, 0.0));
  // a drop is a couple of millimetres across; it is never drawn thinner than about a pixel, and what it would have
  // covered is spread over that width instead
  let px = dist * view.misc.y * 2.0 / view.size.y;
  let w0 = 0.0011 + 0.0012 * k;
  let w = max(w0, px * 0.6);
  let wp = pc + axis * (c.y * 0.5 * len) + side * (c.x * w);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.uv = c;
  // the drop's own length within its streak, the width it was spread over, and the edges of the box
  let fade = smoothstep(0.5, 1.6, dist) * (1.0 - smoothstep(R * 0.72, R * 0.98, max(abs(rel.x), max(abs(rel.y), abs(rel.z)))));
  o.a = sat(0.02 / len * 7.0) * (w0 / w) * fade * select(1.0, 0.8, far);
  if (o.a < 0.002 || o.pos.w <= 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let cc = view.viewProjNJ * vec4f(wp, 1.0);
  let pp = view.prevViewProjNJ * vec4f(wp - v * view.camFwd.w, 1.0);
  o.vel = (cc.xy / max(cc.w, 1e-3) - pp.xy / max(pp.w, 1e-3)) * vec2f(0.5, -0.5);
  // light: the sky all around the drop, and the lamps without a facing term (a drop scatters from any side)
  let irr = textureSampleLevel(irrCube, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let loc = localLights(pc, toCam, toCam, vec3f(1.0), vec3f(0.0), 1.0, 1.0, 1000.0);
  o.col = irr * 0.8 + loc * 1.9;
  return o;
}

@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  // soft across the streak, tapered toward both ends
  let s = (1.0 - in.uv.x * in.uv.x) * (1.0 - in.uv.y * in.uv.y * in.uv.y * in.uv.y);
  let a = sat(in.a * s);
  // premultiplied: the streak adds its own light and hides a little of what is behind it
  o.color = vec4f(hdr3(in.col * a), a * 0.5);
  o.vel = vec4f(in.vel, 0.0, sat(a * 3.0));
  return o;
}`;

class Rain {
  constructor() { this.amount = 0; this.wind = [0.9, 0, 0.6]; this.camVel = [0, 0, 0]; this.u = new Float32Array(8); }
  async init() {
    const module = shader('rain', CODE);
    this.pipeline = await renderPipeline({
      label: 'rain', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    });
    this.ubo = uniformBuffer('rain-u', 32);
  }
  // Called inside the renderer's transparent pass. amount: 0 (none) .. 1 (steady rain).
  draw(pass, r) {
    if (this.amount <= 0.01) return;
    const dev = gpu.device, Li = r.lights;
    if (this.lightsVersion !== Li.version || this.irrView !== r.atmo.irrView) {
      this.group = bindGroup(this.pipeline, 0, [r.main.ubo, r.atmo.irrView, sampler('linear'), Li.ubo, Li.staticBuf, Li.cellBuf, this.ubo], 'rain');
      this.lightsVersion = Li.version; this.irrView = r.atmo.irrView;
    }
    const u = this.u, cv = this.camVel;
    // the rain slants with the wind (stronger aloft than the breeze that moves the smoke) and falls at about 8 m/s
    u[0] = this.wind[0] * 2.6; u[1] = -8.2; u[2] = this.wind[2] * 2.6; u[3] = this.amount;
    u[4] = cv[0]; u[5] = cv[1]; u[6] = cv[2]; u[7] = 1 / 32;
    dev.queue.writeBuffer(this.ubo, 0, u);
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.draw(6, Math.ceil(NEAR * this.amount), 0, 0);
    pass.draw(6, Math.ceil(FAR * this.amount), 0, NEAR);
  }
}

export { Rain };
