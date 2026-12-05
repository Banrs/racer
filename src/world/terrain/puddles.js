// Standing water shared by the ground shaders (road, terrain, the venue's paving): the rings of rain falling on it.
// Needs WGSL_VIEW, WGSL_COMMON (hash22) and, for puddleRings, WGSL_WET (common.js).

// Rain landing on standing water: in every cell of a grid one drop at a time, its ring spreading and dying, two grids
// overlaid. Returns the slope the rings give the surface (x, z). px: metres per pixel (rings smaller than that fade).
const WGSL_RAIN_RINGS = /* wgsl */`
fn rainRings(p: vec2f, px: f32) -> vec2f {
  var n = vec2f(0.0);
  let t = view.camPos.w;
  for (var l = 0; l < 2; l++) {
    let q = p / select(0.21, 0.34, l == 1) + vec2f(f32(l) * 17.3, f32(l) * 9.1);
    let c = floor(q); let f = q - c;
    let h = hash22(c + f32(l) * 31.0);
    let life = t * (1.3 + h.x * 0.9) + h.y;
    let ph = fract(life);
    let ctr = 0.32 + 0.36 * hash22(c * 1.7 + floor(life) * 13.1);              // stays clear of cell borders
    let d = f - ctr; let r = length(d);
    let x = (r - ph * 0.25) / 0.042;
    let edge = smoothstep(0.32, 0.20, r);
    n += d / max(r, 1e-4) * (sin(x * 3.0) * exp(-x * x) * (1.0 - ph) * (1.0 - ph) * edge);
  }
  // the rings' crests are about 2 cm apart: a pixel of a centimetre is their Nyquist limit, past which they alias
  // into a flickering speckle (and the mirror they tilt picks sky or ridge at random). They keep full strength while
  // a crest spans five pixels or more and are gone at the limit; the roughness takes over from them (rainRuffle).
  return n * 0.42 * sat((0.01 - px) / 0.006);
}
// Beyond that limit the rings are not lost but filtered: their slopes become roughness, a ruffled sheet whose lobe
// widens instead of sparkling (the slope variance of unresolved detail folded into the roughness, as for the lake's
// waves; Bruneton et al. 2010). rain: rain falling (0..1) times how much of the pixel is standing water.
fn rainRuffle(rough: f32, rain: f32, px: f32) -> f32 { return mix(rough, max(rough, 0.11), rain * sat((px - 0.004) / 0.006)); }
`;

// Rain on the puddles that wettenPooled (common.js) lays on a surface: the same water level, so the rings fall only
// where the sheet has closed over the relief. s0: the dry surface, s: what wettenPooled returned for it, with the
// same p, h, pool and Ng; px: metres per pixel.
const WGSL_PUDDLE_RINGS = /* wgsl */`
fn puddleRings(s0: Surface, s: Surface, p: vec3f, h: f32, pool: f32, Ng: vec3f, px: f32) -> Surface {
  var o = s;
  if (view.misc.z <= 0.001) { return o; }
  // (the level as wettenPooled sets it)
  let lvl = wetAmount(s0, p, true) * pool * smoothstep(0.94, 0.985, Ng.y) * 1.15;
  let sheet = smoothstep(h - 0.02, h + 0.06, lvl);
  let rain = view.misc.z * sheet;
  if (rain <= 0.01) { return o; }
  let rr = rainRings(p.xz, px) * rain;
  o.N = normalize(o.N + vec3f(rr.x, 0.0, rr.y));
  o.roughness = rainRuffle(o.roughness, rain, px);
  return o;
}`;

export { WGSL_RAIN_RINGS, WGSL_PUDDLE_RINGS };
