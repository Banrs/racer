# Graphics and frame pacing

## Choosing settings

**Auto** starts at High on desktop and Medium on touch devices. It aims for 60 fps by default. The target can follow the measured display rate or request 90 or 120 fps, subject to that rate. A fast frame can still go out on every display tick. Fixed presets retain their own scene pixel budgets. **Resolution scale** multiplies what the budget gives, down to 35 % of the canvas.

Auto measures actual frame intervals and time spent waiting on the GPU queue. It ignores the longest sample in each window and checks for sustained misses before stepping down. While under load it reduces scene resolution first, then lighting detail before allowing finer effects to run at very low resolution. It waits for sustained headroom to raise resolution and longer to restore effects. Auto also limits extra high-DPI output pixels to about 3.15 million while keeping at least CSS resolution on high-DPI screens. The HUD is independent of scene scaling.

Enable **FPS counter** in Settings → Graphics to check a live race. The strip under the lap timer shows the number of drawn race frames per second and the current scene resolution before upscaling. It measures elapsed wall time over intervals of at least a second, restarting after a pause. Browser compositing and the display can still affect how many frames reach the screen.

## Comparing rendering work

These are GPU work counters from a single frame in each scene. On this machine other game development workloads shared the GPU. Frame times and sustained FPS remain unverified.

Chrome 159 on an M4 Pro ran the original `c11da55e6b` bundle and `664b165a09` at 1920 × 1080 High, native FSR and motion blur, with 20 cars. The check advances 49 steps of 1/60 second, replays the original camera transform and field of view on every step, and checks all car positions and orientations against the first run. Both builds have the same light and rain inputs. Values below are original → updated on step 49. Parallel terrain generation and GPU compaction can change individual counts slightly between runs.

| Scene | Indexed triangles | Queued world reflection rays | Rain candidates |
| --- | ---: | ---: | ---: |
| Val d’Arvenne, dry grid | 1,995,381 → 1,195,635 | 194,293 → 23,655 | — |
| Val d’Arvenne, dry chase | 1,483,882 → 1,007,090 | 72,299 → 7,465 | — |
| Sarthe, night storm grid | 2,225,041 → 1,665,137 | 252,482 → 108,409 | 2,241,978 → 681,082 |
| Sarthe, night storm chase | 2,452,923 → 1,229,717 | 198,455 → 130,502 | 2,215,983 → 718,737 |
| Sarthe, night storm cockpit | 2,390,794 → 1,160,042 | 202,740 → 171,898 | 2,166,289 → 595,577 |

Triangles include direct and indirect indexed submissions to the main G-buffer. Shadow maps, mirrors, non-indexed draws, pixel shading and compute work fall outside this counter. The reflection count covers rays passed to the world tracer after screen-space tests. Rain candidates count the drops considered for streaks, before fine culling. These quantities measure different work. A given percentage change in any one of them does not predict the change in frame time.

## Cost of the December 2026 graphics work

GPU time for one frame at 1920 × 1080 High on the M4 Pro, from a fixed camera, with nothing else on the GPU. Each figure is the lower of two runs, except the Nordschleife's new one (median of ten, after the plants' culling moved into one pass; single runs varied by 1.4 ms). The other four were taken before that move. "Before" is commit `321baa1`.

| View | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Nordschleife, woods, s = 12,380 m | 12.4 | 14.4 |
| Val d’Arvenne, woods, s = 2,500 m | 13.8 | 15.1 |
| Sarthe, pit straight | 10.7 | 10.9 |
| Spa, pit straight | 11.6 | 12.1 |
| Nürburgring 24h, pit straight | 11.4 | 11.6 |

The rise in the woods comes from the new broadleaf trees, the undergrowth and the grass behind the barriers. These are still frames without a pack of cars close by; sustained frame rates were not measured.

## What changed

- Cars near the player keep full detail. Dense pack meshes, distant circuit geometry, terrain quadrants and wind-blurred vegetation get separate visibility and detail tests. Steering, collision, the racing surface used by physics and AI stay independent of those tests.
- Broad matte reflections use the prefiltered light probe. Glossy and grazing reflections can still trace the world. Neighbouring reflection samples share work when depth, material and surface direction agree. Ultra traces at full size up to 4.4 million pixels and at half resolution above that, with a separate ray budget.
- High traces alternating cloud samples with history and refreshes the full image on a cut. High also uses a smaller volumetric light grid and updates the environment probe over several frames. Ultra retains the full cloud trace.
- Large and small drops have different sampling budgets. The rain generator rejects terrain-buried cells and compensates the energy of faint streaks it samples more sparsely. Wiper, windscreen, spray and tyre contact stay separate. The spacing of individual streaks changes.
- Native FSR computes thin-feature confidence in the resolve and keeps luma instability in registers. Compared with the previous allocation this removes one 32-bit buffer and a 16-bit target per pixel, about 11.9 MiB at 1080p. Scaled FSR retains its scattered lock buffer and instability pass. Scene scale changes reuse the full-size post-processing targets while rebuilding scene-dependent bindings.
- The GPU can overlap passes. Adding all the per-pass timestamps overstates total frame time.

## Repeat the checks

Use Node 22+, Playwright and a WebGPU-capable Chrome. Give the two bundles in the same order for each comparison. The first supplies the camera for `--work`. For a single-build check, omit `original.html`.

```sh
npm run check
npm test
node tools/graphicsbench.mjs original.html Alpenglow.html --levels=high --work --dry --view=grid
node tools/graphicsbench.mjs original.html Alpenglow.html --levels=high --work --dry --view=chase
node tools/graphicsbench.mjs original.html Alpenglow.html --levels=high --work --view=grid
node tools/graphicsbench.mjs original.html Alpenglow.html --levels=high --work --view=chase
node tools/graphicsbench.mjs original.html Alpenglow.html --levels=high --work --view=cockpit
node tools/graphicsbench.mjs Alpenglow.html --levels=auto --frames=120 --live=15000
node tools/menucheck.mjs Alpenglow.html
```

Timing mode runs without the counter readbacks. It uses each build’s regular camera, 49 warm-up frames, and at most two queued frames. Auto adapts only in the separate live loop. To assess sustained frame rate, repeat under an otherwise idle GPU in the intended window size and verify frame pacing during actual races.

## Historical timing reference

The following older figures predate both builds in the counter comparison. They describe a separate test of build `1b13b58e71`.

Measured 19 December 2026 on the M4 Pro in Chrome 159 with build `1b13b58e71`. The comparison uses the local bundle saved before the optimization pass. Both runs used the same seeded 20-car Sarthe race, RB17 chase view, headlights, night storm at 25.5 mm/h, FSR and motion blur where the preset enables it.

| Preset | Render size | Before (FPS) | Updated (FPS) | Updated ms/frame |
| --- | --- | ---: | ---: | ---: |
| Low | 1440 × 810 | 49.38 | 82.23 | 12.16 |
| Medium | 1920 × 1080 | 31.60 | 49.39 | 20.25 |
| High | 1920 × 1080 | 25.00 | 40.34 | 24.79 |
| Ultra | 1920 × 1080 | 16.12 | 25.47 | 39.26 |
| Auto at startup | 1920 × 1080 | 23.54 | 41.93 | 23.85 |

All rows output 1920 × 1080. Each result measures 120 frames after 49 warmup frames in a fresh headless browser. At most two submitted frames overlap. The measurement includes GPU completion and excludes startup and timestamp readbacks. Auto started on High. To measure its live adaptation separately, run the benchmark without `--live=0`. These short runs are sensitive to system load, thermal state and different track sections. The code tests ran during part of this comparison.
