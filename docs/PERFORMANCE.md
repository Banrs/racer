# WebGPU performance check

Measured 19 December 2026 on the M4 Pro in Chrome 159 with build `1b13b58e71`. The comparison uses the local bundle saved before the optimization pass. Both runs used the same seeded 20-car Sarthe race, RB17 chase view, headlights, night storm at 25.5 mm/h, FSR and motion blur where the preset enables it.

| Preset | Render size | Before (FPS) | Updated (FPS) | Updated ms/frame |
| --- | --- | ---: | ---: | ---: |
| Low | 1440 × 810 | 49.38 | 82.23 | 12.16 |
| Medium | 1920 × 1080 | 31.60 | 49.39 | 20.25 |
| High | 1920 × 1080 | 25.00 | 40.34 | 24.79 |
| Ultra | 1920 × 1080 | 16.12 | 25.47 | 39.26 |
| Auto at startup | 1920 × 1080 | 23.54 | 41.93 | 23.85 |

All rows output 1920 × 1080. Each result measures 120 frames after 49 warmup frames in a fresh headless browser. At most two submitted frames overlap. The measurement includes GPU completion and excludes startup and timestamp readbacks. Auto started on High. To measure its live adaptation separately, run the benchmark without `--live=0`. These short runs are sensitive to system load, thermal state and different track sections. The code tests ran during part of this comparison.

High still needs to save 8.12 ms per frame on the straight to sustain 60 FPS. A separate 124-frame High run on the crowded grid measured 28.85 FPS. The GPU energy counter there fell from about 1.34 to 0.85 joules per frame. It includes other GPU activity and excludes CPU and display power.

## Where time goes

- The CPU builds conservative lists of lights for fog cells, angular shadow masks, visible grass roots, nearby cars for reflections and native FSR filter weights. When a ray starts outside the near region the renderer keeps the entire field. Scaled FSR computes its position-dependent weights in the shader.
- The GPU still determines visibility, traces individual rays and shades pixels. Near the grid the expensive jobs are the opaque geometry, the many overlapping lights and shadows, the reflection search and atmospheric scattering. The GPU can overlap passes, so summing all timestamp intervals overstates the frame time.
- The renderer retains the preset pixel budgets. It updates off-camera indirect light less often and uses fixed-function visibility for distant tree crowns, which can change the order of overlapping branches. The road filter samples both asphalt layers along the projected pixel's major axis. The wet surface can differ slightly in fine grain.
- Faint streaks in heavy rain use a stable per-drop rank and compensate opacity after the optical response. Bright streaks, water impacts, the windscreen and wiper simulation keep separate paths. Individual faint streaks can differ. This uses the sampling principle in [Physically Based Rendering, section 2.2](https://www.pbr-book.org/4ed/Monte_Carlo_Integration/Improving_Efficiency).

## Repeat the checks

Run from the project root with Node 22+, Playwright and a WebGPU-capable Chrome. Pass a saved earlier HTML as the second file for paired runs.

```sh
npm run check
node tools/graphicsbench.mjs Alpenglow.html --frames=120 --live=0
node tools/graphicsbench.mjs Alpenglow.html --levels=high --view=grid
node tools/graphicsbench.mjs Alpenglow.html --levels=high --view=cockpit
node tools/menucheck.mjs Alpenglow.html
```
