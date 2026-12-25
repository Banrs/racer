// What a car is made of, as light finds it: bare carbon, and the materials behind the scans' pictures. cars.js includes these in each
// model's shader. The frame of `n` and `h` is the mesh's own (the car's, or the turning wheel's).
import { MODEL } from './common.js';

const WGSL_CAR_SURFACE = /* wgsl */`
// Laminate under a thin clear skin. Its filaments are rolled sheets of graphite, which mirrors: the 7 to 12 % of daylight that a face
// of carbon in epoxy sends back (solar absorptance 0.88 to 0.93, Kang et al., ICES-2023-123) comes nearly all as from a grey metal.
// That is why it stands grey against the sky and black away from it, where a black paint stays the same.
// Close by, a 2/2 twill of tows 2.35 mm wide shows. A tow is a bundle of parallel cylinders and mirrors from whichever flank faces
// the half vector h of the sun and the sky, so of two neighbours at right angles one is bright and the other dark, and they change
// places as one walks round.
fn laminate(s0: Surface, lp: vec3f, dx: vec3f, dy: vec3f, n: vec3f, h: vec3f, toWorld: mat3x3f) -> Surface {
  var s = s0;
  // (as rough as the lobe of surroundings.js, where its light comes from: a few traced rays a pixel lay on it as dirty blots)
  s.albedo = vec3f(0.055, 0.057, 0.061); s.metallic = 0.9; s.roughness = 0.42;
  s.model = ${MODEL.CLEARCOAT}.0; s.param = 0.285;
  let a = abs(n);
  let side = a.x >= max(a.y, a.z); let top = !side && a.y >= a.z;
  let u = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), side); let v = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), top);
  let pitch = 0.00235;
  let span = vec2f(dot(abs(dx) + abs(dy), u), dot(abs(dx) + abs(dy), v)) / pitch;
  let near = 1.0 - smoothstep(0.2, 0.62, max(span.x, span.y));
  if (near <= 0.0) { return s; }
  let p = vec2f(dot(lp, u), dot(lp, v)) / pitch;
  let c = floor(p); let f = p - c - 0.5;
  let over = fract((c.x - c.y) * 0.25) * 4.0;               // 0, 1: the tow along v lies on top; 2, 3: the one along u
  let warp = over > 1.5;
  let along = select(v, u, warp); let across = select(u, v, warp);
  let off = select(f.x, f.y, warp);                          // from the tow's middle, -0.5 to 0.5
  let run = select(0.5 - over + f.y, over - 2.5 + f.x, warp);   // along the two cells it floats over, -1 to 1
  let bulge = normalize(n + across * (0.3 * off) + along * (0.16 * run));
  let flank = h - along * dot(h, along);                     // (of all the normals a cylinder has, the nearest to h)
  let lit = normalize(mix(bulge, flank / max(length(flank), 0.2), 0.5 * sat(2.0 * dot(flank, n))));
  s.N = toWorld * normalize(mix(n, lit, near));
  s.albedo *= 1.0 - 0.22 * near * smoothstep(0.4, 0.5, abs(off));
  s.roughness -= 0.07 * near;
  return s;
}
// The scans' pictures hold colour and nothing else, so what a part is made of is read back from its colour: neutral greys are
// bare or cast metal, white and colour are paint and plastic, and black is anodised, moulded or painted satin. (The pictures' blacks go
// down to 0.05 % reflectance; no such surface sends back under 2 %.) An all metal part's blacks are its lacquer.
fn pictured(s0: Surface, c: vec3f, metal: bool) -> Surface {
  var s = s0;
  let hi = max(c.r, max(c.g, c.b)); let lo = min(c.r, min(c.g, c.b)); let l = luma(c);
  let neutral = 1.0 - smoothstep(0.14, 0.4, (hi - lo) / max(hi, 1e-3));
  let bare = select(0.85 * neutral * smoothstep(0.06, 0.2, l) * (1.0 - smoothstep(0.5, 0.75, l)), smoothstep(0.03, 0.12, l), metal);
  s.albedo = 0.021 + 0.979 * c;
  s.metallic = bare;
  s.roughness = mix(select(0.46, 0.33, metal), 0.33, bare);
  return s;
}
`;

export { WGSL_CAR_SURFACE };
