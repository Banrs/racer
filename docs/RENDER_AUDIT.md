# Wet-weather rendering audit

The motion references were short DriveClub clips of [a wiper sweep](https://www.imgdumper.nl/uploads8/549710b447909/549710b44369a-gsdgsd.gif) and [wet bodywork and glass](https://i.makeagif.com/media/5-25-2016/dMRSX7.gif). [Afterlight](https://afterlight-piscine-des-ormes.openai.chatgpt.site/) served as a code reference only. Alpenglow uses its own WebGPU renderer. [Lighting and weather](LIGHTING.md) covers the equations, assumptions, controls and sources.

## What changed

| Part of the image | Finding and change |
| --- | --- |
| Light reaching a car | The rectangle at 18 m came from a second contact approximation. The followed car now projects two independently shadowed headlight beams onto the animated mesh. Shadow filtering accounts for the slope of the receiving surface. The RB17’s six cores per side and the long guide have different output. |
| Light returning from the road | Projector hits supply directional first-bounce light. GGX energy compensation and separate clear-coat highlights preserve paint detail in the beam. A second, short-range source models wheel display and shift-light spill inside the cockpit. |
| Airborne rain | Drop size and position used correlated random numbers. The density also outran the fixed buffer after cuts, starving the largest classes. The field now budgets the frustum and motion allowance before generating candidates, with independent marks and glints. Sun, cloud and headlight visibility affect streaks. |
| Spray from cars | Sparse ballistic samples used to carry large amounts of the apparent opacity. Small parcels could also disappear between depth slices. The continuous wake now gets a separate volume source over the distance travelled in each frame. Normalized filtering accounts for the local cell dimensions. Ballistic drops still supply impacts and glints. |
| Cockpit rain | The RB17 uses a driverEye anchor. The previous cockpit check missed it, so the exterior-style water layer could cover the roof and wheel. Glass water is now restricted by the canopy prepass, and the wet visor remains available for open cars. The blade follows the rig, collects water and releases it at the ends and turns. The rubber rolls with the local canopy normal through 64° of travel. |
| Drop population | The old model gave each bead a random radius and grew surviving beads independently of collisions. The new inlet integrates rainfall in mm/h through the moving pane. A pupil filter preserves optical area as the driver looks past the glass. |
| Optics | Windshield water now refracts the outside scene through a finite-height cap with a critical angle and pupil filtering. Camera and visor drops use a separate, softer refraction pass. Metering, glare, bloom, grain and display mapping operate on the lit image. |
| Standing water | The same wheel displacement that parts a wet track now tilts reflections along the raised edges. Short waves spread at a rate that depends on the local water depth. |
| Side glass and mirrors | Water follows the door hinges. The depth mask keeps droplets off the cabin and the open gap. Both convex mirrors correct for the driver’s position. |
| Tyre spray and road impacts | Local water depth, pavement texture, slope and speed feed the tyre emitters. Within 14 m the strongest impact per quarter-metre cell drives both a splash and a travelling ripple. |
| Cloud cover and treelines | Cloud and shadow samples now use separate blue-noise sequences to reduce visible grid patterns. Distant trees keep the trunk at its own depth during the mesh transition. Mixed stands, saplings and hedge clusters break up the exposed line of trunks along the circuit. |
| Reflections and exposure | On supported devices eight samples of the current frame’s air and spray attenuate the reflection. Tail lamps light separate areas on wet tarmac. Jumping from day to night clears stale indirect light. |

## Limits

Distant ripples remain procedural. A visible streak can miss its corresponding impact, particularly when a stronger event occupies the same cell. The blade and drop models simulate water transfer on surfaces. They do not solve three-dimensional flow around the entire car.

Reflected spray uses the primary view’s scattering direction and loses detail outside the visible volume. Low and mirrors use sprites. Only the followed car has two independent projector depth maps. Other cars use combined beams and approximate blockers. Static lamps lack complete mesh shadows. The renderer does not path trace the scene.

## Reproduction and measurements

Run `npm run build` and `npm run check`. With Chrome and WebGPU available, run `node tools/lenscheck.mjs Alpenglow.html high fsr`, `node tools/glasscheck.mjs` and `node tools/spraycheck.mjs`. The first inspects the composite, moving panes and road impacts. The others measure water and spray directly on the GPU. The table includes the earlier matched bead and blade comparisons.

| Check | Observed |
| --- | --- |
| RB17 before the first wipe, matched daytime run at 10 mm/h | Earlier bead model, 1,458 active caps with median footprint diameter 2.74 mm. Current model, 5,586 with median diameter 1.04 mm. These counts cover the simulated pane. |
| One second of incident rain, 10 mm/h at 20 m/s, no wind, model pane | All 11,307 scheduled impacts resolved. Median footprint diameter 0.910 mm, 90th percentile 1.889 mm. The GPU held 5,728.723 µL in caps, with 28.965 µL separately assigned to fine rain. |
| One second at 95 m/s, same collector | 43,141 arrivals. The 24,480 rain slots held 18,166.622 µL and the film held 733.516 µL. Target total for these arrivals was 18,900.385 µL. This intentionally saturates the pool. |
| RB17 blade geometry | Across 81 sampled poses the rubber direction agreed with the local normal within 0.15° and the clip positions agreed within 0.01 mm. The nominal gap of the lip was below 0.2 mm on a denser sweep. |
| Last 6° of a single stroke | A drop 775 mm from the pivot was wiped at 27° and another at the same radius remained at 31.8°. The blade also caught an inboard drop at 31.5° and left one beyond the 32° stop. |
| Dry sweep and reversal | 0 µL created |
| Capture of a spherical cap with a 2 mm footprint radius | 12.200 µL collected |
| Change of direction | 1.952 µL retained and 10.245 µL measured on the pane, against a 10.248 µL target |
| Drainage over 0.2 s | The released water’s centre moved 2.36 cells downhill |
| Tip seeded with 72 µL | 33.406 µL appeared in two drops beyond the rubber. The drops, blade and remaining reservoir totalled 72.000 µL. |
| 0.1 m² extinction area carried through 17 positions near 40 m | Recovered between 99.916% and 99.996% of a single parcel’s optical area. |
| Chase camera at 960 × 540, High with FSR | Water affected 10,878 of 129,600 samples on the half-resolution lens layer. |
| Closed RB17 in the same check | 5,864 wet windscreen samples and 12,346 wet door samples. No water on 376,810 opaque cabin samples. |
| Door opening | Side pane coverage dropped from 63,957 to 15,544 samples. No water on 424,174 opaque samples. |
| Road impacts | 437 occupied cells with 197 distinct ages. |
| Thirty seconds of simulated lens spray at 48 m/s and 10 mm/h | 255 of 1,536 slots active at the end. The busiest tile used 7 of 32 slots. |

In the RB17 chase view at Le Mans in night rain, the median GPU frame span was **22.78 ms at 1280 × 720** and **33.81 ms at 1920 × 1080**. Each run used 28 WebGPU timestamp samples in local headless Chrome on Metal, High with FSR. A short GPU sample cannot establish sustained gameplay frame rates.

The separate strict greenhouse mesh audit flags 124 vertices on the two machined hinge levers near the doors, up to 5.1 mm above the envelope. This matches the unmodified main branch at `3d855d8`. It reported no flipped triangles, degenerate faces or bad vertex normals in the greenhouse.

The [local comparison viewer](../shots/visibility/index.html) contains 19 scenes. Scenes 11–19 compare the build immediately before the latest optics and lighting changes with the updated renderer. Each pair uses the same start, seed, weather and settings. Scenes 01–10 document earlier stages of the spray, glass, blade and cockpit work. The [silent 1080p driving clip](../shots/visibility/Alpenglow-RB17.mp4) shows daytime and night rain. Full-resolution stills show the [daytime cockpit](../shots/visibility/RB17-cockpit.jpg) and the [night chase](../shots/visibility/RB17-night.png). These previews are local files under the ignored `shots` directory.
