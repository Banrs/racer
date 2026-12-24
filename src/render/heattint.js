// The colours a hot exhaust pipe takes. Its metal grows a clear film of oxide, thicker where it runs hotter, and the light
// thrown back by the film's two faces interferes: on a nickel-chromium alloy pale straw, then bronze.
import { ZONE } from '../world/carslot.js';

// Reflectance (linear sRGB) under a film of 0, 8, ... 40 nm: the Airy sum for air, oxide (index 2.3) and metal in daylight,
// averaged over the 5 nm by which the film varies from grain to grain. The metal is the nearest alloy with measured
// constants, a steel with 18% chromium and 9% nickel (Karlsson and Ribbing, J. Appl. Phys. 53, 6340).
const STEP = 8, FILM = [[0.649, 0.611, 0.552], [0.622, 0.572, 0.487], [0.559, 0.477, 0.340], [0.470, 0.348, 0.186], [0.354, 0.211, 0.126], [0.225, 0.136, 0.217]];

// Per model, WGSL in the car's frame: `ahead`, metres from the lip up the pipe; `out`, from the pipe's axis towards the
// point; `r`, its outer radius; `film`, the oxide in nm, hottest nearest the engine.
// A Formula 1 pipe must be an iron or nickel alloy (2026 rules, C15.8.1). The metal of the others is not published, so they
// keep to the thin films, where titanium looks much the same.
const PIPES = {
  // The bodywork's round end pipe, level at the lip and climbing 5 cm to the turbo.
  ferrari_sf26: { zone: ZONE.TEX, r: 0.05, length: 0.42, film: '15.5 + 50.0 * ahead',
    ahead: '2.081 - lp.z', out: 'vec3f(lp.x, lp.y - 0.561 - 0.05 * smoothstep(0.0, 1.0, (1.92 - lp.z) / 0.26), 0.0)' },
  // Two short stubs, one each side of the fin.
  ferrari_499p: { zone: ZONE.TEX, r: 0.043, length: 0.2, film: '16.0 + 70.0 * ahead',
    ahead: '1.381 - lp.z', out: 'vec3f(abs(lp.x) - 0.1045 - 0.025 * ahead, lp.y - 0.632 - 0.02 * ahead, 0.0)' },
  // Twin pipes through the tail panel, straight up to the turbos.
  ferrari_296gt3: { zone: ZONE.MACHINED, r: 0.043, length: 0.3, film: '14.0 + 60.0 * ahead',
    ahead: '2.13 - lp.z', out: 'vec3f(abs(lp.x) - 0.256, lp.y - 0.58, 0.0)' },
  // Two pipes close together, one to each bank.
  alpenglow_arete_gt3: { zone: ZONE.ALLOY, r: 0.047, length: 0.14, film: '15.0 + 90.0 * ahead',
    ahead: '2.0675 - lp.z', out: 'vec3f(abs(lp.x) - 0.125, lp.y - 0.758, 0.0)' },
};

const wgslHeatTint = (id) => id !== 'redbull_rb17' && !PIPES[id] ? '' : /* wgsl */`
// nm: the film's thickness; c: cosine of the angle of view, which shortens the light's way through it (Snell's law).
fn oxide(nm: f32, c: f32) -> vec3f {
  var film = array<vec3f, ${FILM.length}>(${FILM.map((c) => `vec3f(${c.join(', ')})`).join(', ')});
  let x = clamp(nm * sqrt(1.0 - (1.0 - c * c) / 5.29) / ${STEP}.0, 0.0, ${FILM.length - 1}.0 - 0.001);
  let i = i32(x);
  return mix(film[i], film[i + 1], x - f32(i));
}`;

// Applied to a surface s seen along toEye (unit, world), after its zone has given it a material.
const heatTint = (id) => id === 'redbull_rb17' ? /* wgsl */`
  // The tailpipe's oval lip lies in a slanting plane. The studio photographs show polished bare metal: only a breath of straw
  // here, and soot from 13 cm in.
  if ((zone == ${ZONE.METAL} || zone == ${ZONE.CHROME}) && abs(lp.x) < 0.09 && lp.z > 1.3 && lp.z < 1.8) {
    let ahead = 2.4 - 1.078 * lp.y - lp.z;
    let nm = 8.0 + 90.0 * max(ahead, 0.0) + 4.0 * (textureSampleLevel(noiseTex, sampAniso, lp.xz * 2.3, 2.0).r - 0.5);
    s.albedo = mix(0.8 * oxide(nm, abs(dot(s.N, toEye))), s.albedo, smoothstep(0.06, 0.13, ahead));
    s.roughness = max(s.roughness, 0.22);
  }` : !PIPES[id] ? '' : /* wgsl */`
  if (zone == ${PIPES[id].zone}) {
    let ahead = ${PIPES[id].ahead}; let out = ${PIPES[id].out}; let r = length(out);
    if (ahead > -0.01 && ahead < ${PIPES[id].length} && r < ${(PIPES[id].r + 0.003).toFixed(3)} && r > ${(PIPES[id].r * 0.5).toFixed(3)}) {
      let axisUp = in.ry; let axisX = cross(in.ry, in.rz);
      let outward = dot(s.N, axisX * out.x * sign(lp.x) + axisUp * out.y) / r;
      let blotch = textureSampleLevel(noiseTex, sampAniso, vec2f(atan2(out.y, out.x) * 0.16, ahead * 1.9), 2.0).r - 0.5;
      let worn = s.albedo;
      if (outward > -0.3) {
        s.albedo = oxide(${PIPES[id].film} + 7.0 * blotch, abs(dot(s.N, toEye))) * (0.72 + 0.28 * sat(luma(worn) * 5.0));
        s.metallic = 1.0; s.roughness = 0.3 + 0.2 * sat(blotch + 0.5);
      } else {
        // Inside, soot, burnt off to pale ash at the very lip.
        s.albedo = mix(vec3f(0.11, 0.1, 0.09), vec3f(0.018), smoothstep(0.0, 0.03, ahead)); s.metallic = 0.0; s.roughness = 0.85;
        s.ao *= mix(1.0, 0.25, smoothstep(0.0, 0.12, ahead));
      }
    }
  }`;

export { FILM, STEP, wgslHeatTint, heatTint };
