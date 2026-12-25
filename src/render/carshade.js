// The sky a car hides from the road under and around it, baked for each model from its own mesh (tools/bake/shade.mjs; Kontkanen and Laine,
// "Ambient Occlusion Fields", I3D 2005): the cosine-weighted share of the hemisphere left open to a level point, over a
// grid in the car's frame, at the road's height and a hand above it. It moves with the car, so at speed it has neither
// noise nor a history to lose, which rays from a road that passes at 90 m/s always do.
const NX = 30, NZ = 104, HALF_X = 3, HALF_Z = 5.2;                     // (one half: a car is symmetric enough)
const FIELD = NX * NZ, LEVEL = 0.25;

// The including shader declares carShades, one field after another in the order of the cars' models.
const WGSL_CAR_SHADE = /* wgsl */`
fn shadeCell(model: u32, x: i32, z: i32) -> vec2f {
  return carShades[model * ${FIELD}u + u32(clamp(z, 0, ${NZ - 1}) * ${NX} + clamp(x, 0, ${NX - 1}))];
}
// The share of the sky a car leaves open over a level point l of its own frame.
fn carShade(model: u32, l: vec3f) -> f32 {
  let g = vec2f(abs(l.x) * ${(NX / HALF_X).toFixed(4)}, (l.z + ${HALF_Z}) * ${(NZ / HALF_Z / 2).toFixed(4)}) - 0.5;
  let i = vec2i(floor(g)); let f = fract(g);
  let v = mix(mix(shadeCell(model, i.x, i.y), shadeCell(model, i.x + 1, i.y), f.x),
              mix(shadeCell(model, i.x, i.y + 1), shadeCell(model, i.x + 1, i.y + 1), f.x), f.y);
  let edge = smoothstep(0.72, 1.0, max(abs(l.x) / ${HALF_X.toFixed(1)}, abs(l.z) / ${HALF_Z}));
  return mix(mix(v.x, v.y, sat(l.y / ${LEVEL})), 1.0, edge);
}`;

export { NX, NZ, HALF_X, HALF_Z, FIELD, LEVEL, WGSL_CAR_SHADE };
