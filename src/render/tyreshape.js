// The shape of a loaded tyre, in the frame of its spinning wheel (x along the axle, outward). The simulation gives how deep
// the road presses into it and the side force on it (vehicle.js sampleRender); the wheel and its rim stay rigid.
//  - The tread lies flat on the road. The wall over the patch keeps its length as it loses height, so it bows out: an arc of
//    height h and rise a that is shortened by d rises to sqrt(a^2 + 3/8 h d).
//  - The side force carries the patch along the axle, and the belt with it, less and less round the wheel (the belt as a
//    beam on the walls' springs; Pacejka, Tire and Vehicle Dynamics, ch. 5).
const TYRE_REST = 0.005;         // m the road presses into a tyre that carries its share of the parked car

const WGSL_TYRE = /* wgsl */`
// plane: the road in the wheel's frame (its normal, and the hub's height over it). s: x how deep it presses into the tyre,
// y how far the patch is carried along the axle, z the radius of the rim's edge, w the mesh's tread radius (m).
struct Tyre { w: f32, out: vec2f, bow: f32, along: f32, cosine: f32 }
fn tyreAt(p: vec3f, plane: vec4f, s: vec4f) -> Tyre {
  let r = max(length(p.yz), 1e-4); let out = p.yz / r;
  let c = -dot(out, plane.yz) / max(length(plane.yz), 0.5);
  let bow = (sqrt(1.4e-4 + 0.375 * (s.w - s.z) * s.x) - 0.0118) * exp((c - 1.0) * s.w / (2.2 * max(s.x, 1e-3)));
  return Tyre(clamp((r - s.z) / (s.w - s.z), 0.0, 1.0), out, max(bow, 0.0), s.y * exp(1.3 * (c - 1.0)), c);
}
fn tyreShape(p: vec3f, plane: vec4f, s: vec4f) -> vec3f {
  let t = tyreAt(p, plane, s);
  if (t.w <= 0.0) { return p; }
  let free = plane.w + s.x;                                                      // the tread's radius off the road
  let radial = free - s.w - max(0.0, free - plane.w / max(t.cosine, 0.5));
  let q = p + vec3f(sign(p.x) * 4.0 * t.w * (1.0 - t.w) * t.bow + t.w * t.along, t.out * (t.w * radial));
  let h = dot(q, plane.xyz) + plane.w;
  let k = max(0.0, (h + 0.002) * 250.0);                                         // (round over 2 mm where it leaves the road)
  return select(q + plane.xyz * (0.002 * k * k - h), q, h >= 0.002);
}
fn tyreNormal(n: vec3f, p: vec3f, q: vec3f, plane: vec4f, s: vec4f) -> vec3f {
  let t = tyreAt(p, plane, s);
  if (t.w <= 0.0) { return n; }
  let slope = (4.0 * (1.0 - 2.0 * t.w) * t.bow * abs(n.x) + t.along * n.x) / (s.w - s.z);
  let m = n - vec3f(0.0, t.out * slope);
  let flat_ = clamp((dot(q, plane.xyz) + plane.w) * 500.0, 0.0, 1.0);
  return normalize(mix(plane.xyz * dot(m, plane.xyz), m, max(flat_, 0.02)));
}`;

export { TYRE_REST, WGSL_TYRE };
