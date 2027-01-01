# Graphics and frame pacing

## Choosing settings

**Auto** starts at High on desktop and Medium on touch devices. It aims for 60 fps by default. The target can follow the measured display rate or request 90 or 120 fps, subject to that rate. A fast frame can still go out on every display tick. Fixed presets retain their own scene pixel budgets. **Resolution scale** multiplies what the budget gives, down to 35 % of the canvas.

Auto measures actual frame intervals and time spent waiting on the GPU queue. It ignores the longest sample in each window and checks for sustained misses before stepping down. While under load it reduces scene resolution first, then lighting detail before allowing finer effects to run at very low resolution. It waits for sustained headroom to raise resolution and longer to restore effects. A rise that has to be taken back within 40 seconds doubles that wait, up to eight times, so a lap with a wood in it does not change resolution twice each time round. Auto also limits extra high-DPI output pixels to about 3.15 million while keeping at least CSS resolution on high-DPI screens. The HUD is independent of scene scaling.

Enable **FPS counter** in Settings → Graphics to check a live race. The strip under the lap timer shows the number of drawn race frames per second and the current scene resolution before upscaling. It measures elapsed wall time over intervals of at least a second, restarting after a pause. Browser compositing and the display can still affect how many frames reach the screen.

## Release 98e40736a4

This pass preserves all five vehicles’ effective parameters from `9b9c279`. The 19 embedded
assets decode identically to the preceding build. The one-file download includes multiplayer.

| Measure | `9b9c279` | `19f6280252` | `98e40736a4` |
|---|---:|---:|---:|
| HTML, bytes | 26,145,715 | 19,057,594 | 18,965,937 |
| JavaScript lines in `src/`, including WGSL, comments and blank lines | 71,385 | 71,899 | 71,354 |

The final pass consolidated shader declarations, camera water grids and particle drawing,
shortened internal documentation, and removed the legacy base-85 reader from the runtime
source. The release encoder and removal of unused light italic weights also reduce download
size. The game still bundles all 230 mapped characters of the Latin italic face.

### Checks during the final pass

- The 20-car SF-26 straight at 1080p Ultra used 1,573,162 main-view triangles in both
  builds. On the same four-thread software renderer, requested resources fell from
  1,474.2 to 1,473.4 MiB. Median render time changed from 3,709 to 3,631 ms
  (−2.1%) and the mean from 3,881 to 3,692 ms (−4.9%). This shorter run compared
  `19f6280252` with the integrated renderer before final cleanup. It alternated 14 frame
  pairs and excluded the first three. The change is small relative to timing variability.
- The direct-depth path builds the first three reflection levels in one dispatch at 1080p.
  On seven aligned input sizes through 4K, all 5,092,773 values matched the individual
  reductions. The alternative that also copies full-resolution depth was slower in three
  repeat runs. Limited texture slots and irregular image sizes keep the separate reductions.
- An offline Mesa RADV compile of the native temporal pass went from 2,007 to 1,931
  instructions on Navi 21 and 2,187 to 2,097 on Navi 31. The moving wing intersections
  on High and Ultra add work. Carrying the closest hit from one part to the next brought
  the world and paint passes back to 128 vector registers on Navi 21 after an intermediate
  version used 168. On Navi 31 these passes use 144, up from 120 before the wing repair.
  The diffuse pass uses the same registers as before the repair on each target. These
  compiler counts do not predict frame times on the target PC.
- In a 55-frame 897 × 507 temporal replay with resolution changes and a camera cut,
  all except six channels in one frame matched exactly. The largest absolute difference
  in the linear half-float output was 0.000031.
- For five seeded trackside builds the sum of final CPU staging capacities at mesh submission
  fell from 1,293,487,616 to 415,917,464 bytes. The same 344,379,500 bytes were occupied.
  This sum spans multiple circuits and buffers. It does not measure peak memory.
  Terrain setup now takes 10 queue submissions, down from 37 in the Alps and 19 elsewhere.
- An isolated Chromium canvas test alternated eight batches of 155 instrument draws per
  model. Median time per redraw fell from 0.87 to 0.38 ms for the SF-26, 0.95 to 0.47 ms
  for the 499P and 0.92 to 0.52 ms for the 296. These times exclude the rest of the frame.

**Hardware FPS remains unverified.** A useful check on the target PC is a 15-second
live run of the grid and wet cockpit at 1920 × 1080 on Medium, then Ultra. Record both
the typical frame interval and the 95th percentile along with the graphics adapter.

## Previous full comparisons against 9b9c279

These are **software rendering results** for the source of build `19f6280252` at 1920 × 1080,
compared with `9b9c279`. The first number in each pair is the original. A four-thread Mesa
Lavapipe device ran the WebGPU passes through Dawn with BC texture compression off. The times
describe that CPU workload. A physical GPU can have different bottlenecks, and a complete
60 fps frame has only 16.67 ms for simulation and rendering together.

| Scene | Preset | Main-view triangles | Resources in MiB | Mean render time in ms | Time change |
|---|---|---:|---:|---:|---:|
| SF-26, Arvenne grid | Medium | 1,607,491 → 1,083,495 | 1,496 → 1,265 | 3,177 → 2,324 | −26.9% |
| SF-26, Arvenne straight | Ultra | 3,046,613 → 1,573,162 | 1,992 → 1,474 | 6,545 → 3,448 | −47.3% |
| 499P, Sarthe cockpit, night storm | Medium | 1,857,358 → 1,181,706 | 1,743 → 1,463 | 5,046 → 3,594 | −28.8% |
| 296 GT3, Nordschleife forest | Medium | 1,512,294 → 928,185 | 1,678 → 1,429 | 4,455 → 3,487 | −21.7% |

Both versions replayed the same 20 cars, wheel and aero poses, camera, field of view and sun
in separate processes. After six warmup frames we counted resources and submissions on frame
seven. We then alternated the order of the two versions for 25 frames, waiting for the queue
after each. The table reports the mean WebGPU timestamp span of the last 22 frames. Median
changes in the same order were −26.3%, −47.8%, −28.0% and −23.6%.

The triangle counts cover indexed main-view geometry and grass before clipping. Smaller visible
groups take more indirect commands. In the storm, the main pass used 67 → 141 such commands.
The single rear view, counted separately, submitted 1,473,030 → 202,016 triangles. Spray and rain
continued to simulate, with 39,622 → 44,287 rain streaks on the sampled frame.

Resource figures count live buffer and texture requests including mip levels, subtracting
explicit releases. They exclude driver overhead, alignment, swap chain and any later allocations.
They do not measure physical VRAM residency.

To repeat the scene types on hardware, use `--scene=grid`, `--scene=straight`, `--scene=storm`
or `--scene=forest` with `tools/graphicsbench.mjs`. The browser version uses its own seed, warmup
and wall clock. Its results are most useful in pairs on the **same machine**. Compare both
`--work` and timed replay, then remove `--replay` for normal driving.

```sh
node tools/graphicsbench.mjs original.html Alpenglow.html --scene=forest --levels=medium --work
node tools/graphicsbench.mjs original.html Alpenglow.html --scene=straight --levels=ultra --replay
node tools/graphicsbench.mjs original.html Alpenglow.html --scene=storm --levels=medium --replay
node tools/graphicsbench.mjs original.html Alpenglow.html --scene=grid --levels=medium --live=15000
```

### Resolution changes

The display history remains at output resolution as in [Epic's dynamic resolution guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/dynamic-resolution-in-unreal-engine).
Camera changes follow [AMD's reset guidance](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/super-resolution-upscaler/).
For a test at Val d’Arvenne we recorded the upscaler inputs of a moving SF-26 over 57 frames, including
seven changes of scene scale between 55 and 100 percent and one change of camera. We also repeated the
same motion at a fixed 960 × 540. On the first frame of each scale step, keeping the previous sample grid
reduced RMS error against that continuous native run by 26 percent overall. We compared luminance after
the resolve with a common compressive display curve. This isolates the transition, before motion blur and
the game’s final film response. A fresh upscaler at the camera cut and the running instance then produced
identical pixels on all ten remaining frames.

## Earlier hardware measurements

### Comparing rendering work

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

### Cost of the December 2026 graphics work

GPU time for one frame at 1920 × 1080 High on the M4 Pro, from a fixed camera, with nothing else on the GPU. Each figure is the lower of two runs, except the Nordschleife's new one (median of ten, after the plants' culling moved into one pass; single runs varied by 1.4 ms). The other four were taken before that move. "Before" is commit `321baa1`.

| View | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Nordschleife, woods, s = 12,380 m | 12.4 | 14.4 |
| Val d’Arvenne, woods, s = 2,500 m | 13.8 | 15.1 |
| Sarthe, pit straight | 10.7 | 10.9 |
| Spa, pit straight | 11.6 | 12.1 |
| Nürburgring 24h, pit straight | 11.4 | 11.6 |

The rise in the woods comes from the new broadleaf trees, the undergrowth and the grass behind the barriers. These are still frames without a pack of cars close by; sustained frame rates were not measured.

### Changes measured above

- Cars near the player keep full detail. Dense pack meshes, distant circuit geometry, terrain quadrants and wind-blurred vegetation get separate visibility and detail tests. Steering, collision, the racing surface used by physics and AI stay independent of those tests.
- Broad matte reflections use the prefiltered light probe. Glossy and grazing reflections can still trace the world. Neighbouring reflection samples share work when depth, material and surface direction agree. Ultra traces at full size up to 4.4 million pixels and at half resolution above that, with a separate ray budget.
- High traces alternating cloud samples with history and refreshes the full image on a cut. High also uses a smaller volumetric light grid and updates the environment probe over several frames. Ultra retains the full cloud trace.
- The rain generator rejects terrain-buried cells and generates only the drops near enough to cover a visible share of a pixel, which at speed are few. Wiper, windscreen, spray and tyre contact stay separate.
- Native FSR computes thin-feature confidence in the resolve and keeps luma instability in registers. Compared with the previous allocation this removes one 32-bit buffer and a 16-bit target per pixel, about 11.9 MiB at 1080p. Scaled FSR retains its scattered lock buffer and instability pass. Scene scale changes reuse the full-size post-processing targets while rebuilding scene-dependent bindings.
- The GPU can overlap passes. Adding all the per-pass timestamps overstates total frame time.

## Where the mirror views save work

At 2112 × 594 with 20 mixed cars, the off-axis views can be some of the smallest render targets in a frame.
The change here is to the geometry they request. Bodies and wheels use the available pixel centres, and
each active mirror gets a separate list of road, terrain and vegetation. One plant dispatch writes all
those lists after the main and shadow passes have finished using the same memory.

The following WebGPU counters isolate the mirror changes during development. Both sides already have
the main-view optimisations, and both use the same counter code. The numbers are indexed triangles sent
to the geometry pass on a single frame. The main view totals were identical in each pair.

| Cockpit and scene | Faces | Before | After | Main view |
|---|---:|---:|---:|---:|
| 499P, Medium, Sarthe at 3250 m, night storm | 3 | 2,036,328 | 948,773 | 1,655,346 |
| RB17, Ultra, Nordschleife at 8960 m, clear afternoon | 2 | 4,361,674 | 1,343,585 | 3,372,322 |

An extra 200 m of padding on the culling planes made no difference to the colour, normal, material,
velocity or depth attachments in these five views. Timings still depend on how much of the frame is
spent shading pixels or running compute passes.

## Geometry used by rays

[Ylitie, Karras and Laine (HPG 2017)](https://research.nvidia.com/sites/default/files/publications/ylitie2017hpg-paper.pdf)
describe a 48-byte triangle layout. Here the venue keeps one vertex, two edges and the material in those
48 bytes. We interpolate the original full-precision UVs from a separate table only for materials that
need them. The same binding holds the BVH, triangles, table and tree grid. The Nordschleife buffer goes
from 66.31 to 55.99 MiB and Sarthe from 56.61 to 48.26 MiB. Car triangles still occupy 64 bytes.

The [car hierarchy](../src/render/rtscene.js) uses 16 bytes per node, down from 32. Round bounds
outwards on a power-of-two grid for each model axis. A ray changes units once at the root and keeps
its distance in metres. The two child boxes share an aligned 32-byte block. Save the pending child's
index or triangle range on the traversal stack so a pop needs no second fetch. For the five models
together the GPU buffer shrank from 19,347,232 to 16,879,360 bytes. The model files are unchanged.

Diffuse rays from a pixel now visit nearby angles in succession. This changes evaluation order while
preserving the sample directions. Diffuse, glossy and cached panel rays share the same surface lighting
code after selecting a hit. In a 1080p Ultra cockpit capture, offline compilation for Navi 21 with
Mesa RADV reduced the diffuse shader from 12,542 to 9,331 instructions and from 168 to 128 vector
registers per thread. These counts describe one compiler target. Nearest-surface shading does extra
intersection work and took about 8% longer for this pass on the software Vulkan device.

## What the benchmark counts

`--work` captures each indirect draw’s index and instance counts at the end of its pass. Sampling them at the
end of the frame could read a mirror’s counts after its buffers had been reused. The main result includes
the opaque G-buffer and the visible grass tufts. `mirrors` reports its own totals across all active faces.
Counts include the triangles that reached the draw command, before raster clipping or depth rejection.
Separate counters show queued world rays across all row batches and the number of tiles sent to the
lacquer pass. A `null` ray count means no queue was allocated. Medium still traces screen reflections. `panels` reports requests for
[reflected bodywork](LIGHTING.md#reflected-bodywork), the number processed and total ready entries.
Concurrent reservations can exceed 128 requests. Only 128 jobs run and excess requests retry.
The check also rejects any entry still awaiting completion after that frame.

`--work` and `--replay` lock the rendered camera, car bodies, wheels, aero and sun to the first build’s
recording. Simulation still runs for the weather and effects. Use ordinary timing and live checks as well
to include changes in how a car or camera actually moves.

## Repeat the checks

Use Node 22+, Playwright and a WebGPU-capable Chrome. Give the two bundles in the same order for each comparison. The first supplies the poses for `--work` and `--replay`. For a single-build check, omit `original.html`.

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

Timing mode runs without the counter readbacks. By default it warms up for 49 frames and
allows at most two queued frames. `fps` measures fixed-step throughput independent of vsync.
`gpu` and `gpuP95` use a separate set of timestamp queries on supporting devices. Check
`adapter` for the vendor, architecture, fallback status and use of BC textures when available.

Use `--live=15000` under an otherwise idle GPU to exercise the normal loop. Only this loop
adapts Auto. `live.fps` measures queue completions. `p50Ms`, `p95Ms` and `p99Ms` are gaps
between render starts, so a stall can show up even at a high average frame rate. `steps` lists
changes in tier and internal resolution. The compositor and monitor can still affect presentation.
