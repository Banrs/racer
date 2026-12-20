// Render-only bindings. Leave the model, its part IDs, the passenger
// restraints and the static pedal pins unchanged. The webbing moves in
// the seat's YZ section. It has no texture map, so the motion target
// fits in the existing UV and spare normal component.
import { WHEEL_PATH } from '../world/people/cabin.js';

const BRAKE = 247, THROTTLE = 248, BELT = 249;

function cabinParts(body, rig) {
  const parts = body.parts ? body.parts.slice() : new Uint8Array(body.zones.length);
  const tag = (range, part) => parts.fill(part, range.first, range.first + range.count);
  tag(rig.pedals[0], BRAKE);
  tag(rig.pedals[1], THROTTLE);
  tag(rig.belt, BELT);
  return parts;
}

function packBelt(builder, belt) {
  const { first, motion } = belt;
  for (let i = first, j = 0; j < motion.length; i++, j += 3) {
    builder.f32[i * 8 + 5] = motion[j];
    builder.f32[i * 8 + 6] = motion[j + 1];
    builder.i16[i * 16 + 9] = Math.round(32767 * motion[j + 2] / Math.PI);
  }
}

// Same binding for geometry, history and shadows. The three cabin
// channels share the baked helmet's slot on cars with a skinned driver.
function cabinMotionWgsl(model) {
  const rig = model.driverRig;
  if (!rig) return '';
  const wheel = model.articulations.find(a => a.channel === 'steer');
  const rotate = ({ pivot, travel }, channel) =>
    'rotAbout(a, vec3f(' + pivot.join(', ') + '), vec3f(1, 0, 0), ' + travel + ' * controls.' + channel + ')';
  return `
const wheelPath = array<vec4f, ${WHEEL_PATH.length}>(${WHEEL_PATH.map(v => 'vec4f(' + v.map(x => x.toFixed(8)).join(', ') + ')').join(', ')});
fn cabinPart(part: i32) -> bool { return part == ${wheel.part} || (part >= ${BRAKE} && part <= ${BELT}); }
fn cabinMotion(a: Art, v: VIn, part: i32, controls: vec3f) -> Art {
  if (part == ${wheel.part}) {
    if (controls.z >= 0.0) { return a; }
    let u = sat(1.0 + controls.z) * ${WHEEL_PATH.length - 1}.0;
    let i = min(u32(u), ${WHEEL_PATH.length - 2}u);
    let shift = mix(wheelPath[i], wheelPath[i + 1u], u - f32(i));
    let b = rotAbout(a, vec3f(${wheel.pivot.join(', ')}), vec3f(1, 0, 0), shift.w);
    return Art(b.p + shift.xyz, b.n);
  }
  if (part == ${BRAKE}) { return ${rotate(rig.pedals[0], 'x')}; }
  if (part == ${THROTTLE}) { return ${rotate(rig.pedals[1], 'y')}; }
  if (controls.z <= 0.0) { return a; }
  let n = rotV(a.n, vec3f(1, 0, 0), v.normal.w * 3.14159265 * controls.z);
  return Art(a.p + vec3f(0, v.uv * controls.z), n);
}`;
}

export { cabinParts, packBelt, cabinMotionWgsl };
