// Deterministic anatomical and stylistic profiles for the 20 drivers on the grid.
// Base MakeHuman CC0 figure is the average WEC/F1 male athlete (1.77 m barefoot, ~72 kg lean athletic).
// Each driver varies subtly in stature, MakeHuman CC0 build morph (-1 lean F1 .. +1 stockier WEC), shoulder/torso
// proportions, stride cadence, ready-stance asymmetry, and helmet stripe pattern so no two drivers on the
// Le Mans start line look cloned while everyone still fits cleanly inside both the LMH and F1 cockpits.
import { mulberry32, clamp } from '../../core/math.js';

const BASE_HEIGHT = 1.77;
const DRIVER_COUNT = 20;

// Build a deterministic table of 20 distinct, realistic WEC/F1 driver physiques.
// Driver 0 ("You") is the canonical 1.77 m / neutral-athletic baseline; drivers 1..19 span 1.69 m .. 1.85 m.
const PROFILES = (() => {
  const list = [];
  for (let id = 0; id < DRIVER_COUNT; id++) {
    if (id === 0) {
      list.push({
        id: 0,
        height: BASE_HEIGHT,
        heightScale: 1,
        build: 0,
        shoulderScale: 1,
        torsoScale: 1,
        legScale: 1,
        strideScale: 1,
        armCarry: 0,
        stanceSeed: 0.25,
        helmetPattern: 0,
        suitPattern: 0,
      });
      continue;
    }
    const rnd = mulberry32(0x41a7e001 + id * 2654435761);
    // Approximate Gaussian sum of 3 uniforms in [-1, 1]
    const gauss = () => ((rnd() + rnd() + rnd()) / 1.5 - 1);
    const height = clamp(BASE_HEIGHT + gauss() * 0.055, 1.69, 1.85);
    const heightScale = height / BASE_HEIGHT;
    const build = clamp(gauss() * 0.68, -0.85, 0.85);
    const shoulderScale = clamp(1 + gauss() * 0.035 + build * 0.018, 0.95, 1.06);
    const legRatio = clamp(1 + gauss() * 0.022, 0.975, 1.025);
    // Keep total standing height equal to heightScale while subtly varying leg-vs-torso split
    const legScale = heightScale * legRatio;
    const torsoScale = heightScale * (2 - legRatio);
    const strideScale = clamp(legScale * (0.97 + rnd() * 0.06), 0.93, 1.08);
    const armCarry = (rnd() - 0.5) * 0.14;
    const stanceSeed = rnd();
    const helmetPattern = id % 5;
    const suitPattern = (id + (id >> 1)) % 4;
    list.push({
      id,
      height,
      heightScale,
      build,
      shoulderScale,
      torsoScale,
      legScale,
      strideScale,
      armCarry,
      stanceSeed,
      helmetPattern,
      suitPattern,
    });
  }
  return list;
})();

function driverProfile(id) {
  const n = PROFILES.length;
  const i = ((Math.trunc(id) % n) + n) % n;
  return PROFILES[i];
}

export { BASE_HEIGHT, DRIVER_COUNT, PROFILES, driverProfile };
