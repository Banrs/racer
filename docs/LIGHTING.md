# Headlights, weather and camera response

In the RB17, press **L** to cycle through Auto, On and Off. For a clear view of the cutoff, use the bonnet camera at night on the Hunaudières straight at Le Mans. Auto fades the beams in near sunset. A car without headlamp anchors casts no beam.

[Afterlight · Piscine des Ormes](https://afterlight-piscine-des-ormes.openai.chatgpt.site/) provided a code reference for the illumination, moving rain and camera pipeline. Alpenglow implements those techniques in WGSL for its own scene, lights and car models. Short DriveClub clips of [the blade moving across wet glass](https://www.imgdumper.nl/uploads8/549710b447909/549710b44369a-gsdgsd.gif) and [water on the car and windows](https://i.makeagif.com/media/5-25-2016/dMRSX7.gif) provided motion references. The measurements below are for this game.

## Sun and moon shadows

The [cascade scheduler](../src/render/shadows.js) estimates motion in shadow texels from wind, the sun’s changing angle and the camera’s travel. The first cascade updates every frame. The other three redraw static casters when they lose coverage or their error grows, with an age limit to prevent starvation. Cars and other moving casters draw over the cached depth. Before that draw, a compute pass saves just the 16 × 16 tiles it can touch. A draw restores those tiles before the next use. If a caster would overflow the tile list, the layer gets a fresh static pass.

With WebGPU [depth clamping](https://www.w3.org/TR/webgpu/#depth-clip-control), four orthographic depth maps use 16 bits per sample. The light space includes the receiver sphere and enough depth toward the light to reach the maximum penumbra. At filter radius `r` in texels, texel size `t` in metres and angular spread `s`, that extra distance is `2rt/s`, up to the scene’s caster limit. More distant casters still cast a silhouette. The CPU keeps at least the whole receiver sphere plus 90 m toward the light, including at ultrawide aspect ratios. The near cascade no longer spends most of its precision on empty sky.

At 4096², the four maps use 128 MiB and the three tile stores can hold 10.5 MiB. Each saved word holds two neighbouring depth samples. Slope bias remains in the rasterizer and the shader still offsets the receiver. A second constant bias would separate the tyres from their shadows. Without depth clamping, maps and backups use floating-point depth at 32 bits. Perspective headlights always retain float depth. See [GPU Gems 3, chapter 10](https://developer.nvidia.com/gpugems/gpugems3/part-ii-light-and-shadows/chapter-10-parallel-split-shadow-maps-programmable-gpus) on fitting the light volume and [Microsoft’s depth bias equations](https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-output-merger-stage-depth-bias).

## From the lamp to the road

1. [Game](../src/game/game.js) transforms each lens position, aim and right vector by the interpolated car pose. This keeps the cutoff aligned with the body through banking and braking. [Lights](../src/render/lights.js) packs the followed car’s lamps first. Other cars use one combined beam each to limit the cost of a full grid.
2. [Headlights](../src/render/headlights.js) rasterizes independent 1536 × 1024 depth maps from the lenses. The road, shadow-casting track structures and rival cars can intercept the beam. The emitting car is excluded. A surface gets five filtered comparisons, with the radius widening as the blocker separates from the receiver. Air, rain and particles each use one comparison per contributing projector. Switching off the lamps skips the projector passes.
3. Each light fits 32 patches to its first hits. A patch gets the receiver colour and normal where camera depth agrees with the projector. Offscreen hits use a geometric normal and neutral reflectance. The patches feed a 24 × 12 × 44 grid that moves with the car. It stores the strength and direction of the first diffuse bounce. Behind the lenses, four segments approximate light scattered back through the air. The angular integral only includes air up to each first hit or 10 m, whichever comes first.
4. [Deferred lighting](../src/render/lighting.js) combines the direct, indirect and reflected light. The [GGX lookup table](../src/render/reflectance.js) integrates 128 visible normals per cell and accounts for repeated reflections between facets. Car clear coat and polished aggregate use separate highlight widths. The coat's highlight widens with the panel's curvature across a pixel (`coatAlpha2`), so a distant glint dims instead of flickering, and it is never brighter than the sun's disc or the lamp.

### Reading a shadow at 18 m

Each projector draws the animated wheel and body meshes from its own lens. It uses the medium model at close range and the far model at distance. The shadow comes from the nearest surface in each map. The two beams overlap, so a wheel can block one beam while the other still lights the road. A low light can reach under the rear diffuser.

For lamps without a projector, the sector mask tests other cars against a [rounded hull and canopy](../src/render/carProfile.js). Distant sunlight and rain collisions also use that shape. A soft contact term darkens the ground under the chassis.

At a point on the receiving car, those simple shapes would either block every lamp or let light through the cabin wall. The [body shadow field](../src/render/bodyShadows.js) uses the actual opaque body mesh. This adapts the object-space idea in [Zhou et al., *Precomputed Shadow Fields for Dynamic Scenes*](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/shadowfields.pdf) to directional depth comparisons on the object itself.

Once per set of cars, five instanced draws pack 37 views per model into a shared third layer of the projector texture (6 MiB). Each 128 × 64 view fits the projected body. Receivers transform the lamp direction to car space, interpolate between adjacent directions and discount back-facing samples. Nearly horizontal beams need two filtered comparisons. Higher lamps need up to four. This approximates the body at medium detail in its rest pose. It misses moving wheels and doors, and light from below the car uses the horizontal views.

A following car can light the point from almost the same direction as several more cars behind it.
A fragment records which of the 16 lowest directions have zero visible contribution. Two such
neighbours block a whole interval. The shortcut applies only where no higher ring contributes.
We test these headlights against the body before shading them, since individually faint beams
can otherwise add up to a glow inside the cabin.

The RB17’s six LEDs per side and the continuous running-light guide use separate material zones, including in reflections. The guide’s output follows the incident exposure estimate, keeping the line legible beside the brighter LED cores. Both emitters switch off together.

The nearest running lights and brake lamps illuminate wet tarmac from their own anchors. The spray pass skips lamps already present in the dynamic light list. This keeps two separate reflections beside the central rain light without duplicating the red haze.

### Finite sources

If a lamp fills a glossy reflection, the bright region follows the shape of the lamp. Simply increasing roughness flattens its centre and brightens the tails. The sun, local lamps, dashboard and lake use the same [disk integral](../src/render/lighting.js). The sun uses the same projected area as the sky shader. A lamp uses its emitter radius and distance. Range, beam pattern, occlusion and surface roughness stay independent.

With GGX parameter α, write A = α². In a plane of half-vector slopes, the normalized GGX kernel is A / (π(A + r²)²). Its mean over a disk of radius R at radial offset s is (1 − q/t)/(2πR²), where q = s² + A − R² and t² = q² + 4AR². The shader rationalizes the quotient to keep the point-source limit finite. Projection into half-vector space stretches the light across the view plane by 1/(V·H). We match this ellipse with a disk using the geometric mean of the two broadened widths and a direction-dependent radial offset. This approximation is least accurate for a nearby source crossing the horizon. When the source fills the lobe we move the Fresnel angle towards the mirror ray.

The wheel renderer resolves the number of lit LEDs once per car. The reflected and visible LEDs share that fraction, colours and 7 Hz clock. The nearby trim receives diffuse and specular light from the projected area of the LCD, with average brightness estimated from linear-light samples of the generated dashboard. The assumed lens area and single diffuse return from the trim are approximations.

The light follows the display's actual mount. On the 499P, SF-26 and RB17 the LCD rotates with the steering column. In the 296 and Arête the LCD stays on the dashboard. A separate hooded light above the column illuminates the controls with a cone, inverse-square falloff and a cosine receiver term. It fades at dawn. Pale legends on textured steering wheels transmit a little light. The 1.5 cd lamp limit and 2 cd/m² limit on the legends are game calibrations. The [NHTSA display glare guidance](https://www.nhtsa.gov/sites/nhtsa.gov/files/documents/812360_humanfactorsdesignguidance.pdf) on page 6-14 informed the dark backgrounds and automatic night dimming.

Background reading includes [PBRT on area lights](https://www.pbr-book.org/4ed/Light_Sources/Area_Lights), [Karis on finite light sources](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf#page=15) and [Heitz et al. on polygonal light integration](https://eheitzresearch.wordpress.com/415-2/).

### Sampling the cars

[Diffuse rays](../src/render/ssr.js) sample a cosine-weighted hemisphere. They start on one of four subgrids in turn. On a miss in screen space, the tracer tests the originating car first. Every time it finds a closer body or wheel it intersects the remaining candidates with the bins of the shorter segment. Doors, windows and the driver's helmet retain their usual visibility rules.

For 5, 6 and 8 rays we [stratify squared radius](https://www.pbr-book.org/4ed/Sampling_and_Reconstruction/Stratified_Sampler) and advance the azimuth by 0.4, 0.30142 and 0.375 turns respectively. Each frame shifts the whole pattern. The original increment of about 0.755 turns sent rays 1 and 5 in nearly the same direction. The new shifts were selected by comparing the variance of visibility and broad to narrow lighting lobes, both on consecutive frames and at the four-frame return interval. Medium keeps its original three-ray pattern.

To check the effect after denoising, the same depth, previous radiance and vehicle poses drove parallel [GI histories](../src/render/gi.js) at 3, 5, 6, 8 and 96 rays. Against the 96-ray estimate, weighted RMS luminance error fell 7.2%, 6.8% and 3.1% for 5, 6 and 8 rays over 24 moving frames on the Nordschleife. The changes were 6.3%, 6.7% and 5.3% over 32 sunny frames at Val d’Arvenne. Errors are divided by reference luminance plus its median across car pixels for that frame. This measures sampling noise relative to a higher ray count with the same renderer. The 96-ray image has its own noise and display filtering further changes the result.

The car filter follows [Schied et al.](https://research.nvidia.com/sites/default/files/pubs/2017-07_Spatiotemporal-Variance-Guided-Filtering%3A/svgf_preprint.pdf).
Bilinear reprojection combines the second moments of valid taps, including differences in their means.
We update the variance in full precision and store its square root. In a night cockpit much of the
squared signal would fall below the normal range of half precision. A separate estimate from this
frame’s neighbourhood widens the filter on newly visible surfaces. Each step works on occupied
tiles only, alternating between the previous history and the car pixels of the final image. The
depth test protects the surrounding probe light.

We replayed 24 frames per view at 960 × 540 with identical ray inputs for the old and new filters.
Against an independent 48-ray estimate with full-precision histories, weighted RMS luminance error
on the cars fell 5.5% in the 499P cockpit in a storm at night, 2.1% in the SF-26 cockpit in sunshine
and 0.2% behind a 296 in night rain. The cockpits used Medium and the chase view used Ultra. These
are comparisons of the filtered indirect light before compositing and tone mapping.

## From the road to the display

[The camera](../src/render/cameraResponse.js) meters 2,560 samples of the resolved linear image. It also measures bright surfaces in the main beams. On an unlit track the incident light estimate includes the road about 20 metres ahead, so the iris can adapt to the headlights. Under floodlights it is what the lamps put on the level road underfoot and up to 45 metres ahead (`roadLight`); the nearer a scene is to being lit by lamps alone, the further the meter may go above that estimate. Camera cuts reset the exposure history; a step of the render scale does not. The first 16 bytes of the meter remain available to both temporal resolvers.

In a cockpit the camera meters the view outside: the cabin, five stops darker, counts for a twenty-fifth. A large jump in solar elevation invalidates cached indirect light before tracing reflections. By day the meter aims a third of a stop higher than at night, so sunlit asphalt shows as a mid grey and white paint as nearly white. Six bloom levels feed the final pass. There is no brightness threshold: every pixel gives up the same small share of its light (about 5%), so an evenly lit area is unchanged and only sources much brighter than their surroundings show a halo. A quarter-resolution aperture filter isolates narrow highlights from their broad halo. The lens model includes slightly warm scatter, a visibility test for sun diffraction, dispersion near the edges, vignetting and shadow grain. The film response is a sigmoid in log exposure, applied in a slightly narrowed gamut so saturated surfaces fade towards white as they overexpose. Exposed 0.18 is shown at 0.20, and about 2.3 at white. Nearly pure lamp colours keep their hue, and the shadows keep about the colour the scene has, which the slope of the curve would otherwise deepen. There is no grade by the hour: one white balance, for daylight at 6000 K, holds from morning to night and in rain. SDR and extended-range output share the curve up to paper white. Straight lines retain the camera projection so the visor and HUD stay aligned.

[Local exposure](../src/render/localexposure.js) then evens out large bright and dark regions, as a photographer would dodge and burn. A bilateral grid (position by log luminance) finds how far each region sits from middle grey. The final pass takes back about a quarter of that distance in bright regions and a fifth in dark ones, a tenth after dusk. It works on regions, so edges keep their contrast and show no halo.

## Surfaces beside and under the car

[Natural ground](../src/render/common.js) (`layWild`) reads each material in patches one or two tiles across, mirrored and shifted, so turf, soil, gravel, rock, snow and run-off asphalt do not repeat visibly. Grass blades pick the patch of the turf beneath them. Rough ground, rock and concrete return more light toward the sun than a Lambert surface (`roughDiffuse` in [reflectance.js](../src/render/reflectance.js)).

The ground materials are procedural: the GPU paints them at load ([materials.js](../src/render/materials.js), [textures.js](../src/render/textures.js)), each of the stones, blades, leaves or facets it consists of, at their real size on a tile of `metres`. The painting is then graded to the mean colour and roughness, and the mean and deviation of the height, that its entry in `SURFACES` asks for; the normals and the shade in the hollows follow from the heights.

Loose ground (gravel, leaf litter, soil, snow) has depth near the camera: `layDeep` in [common.js](../src/render/common.js) follows the line of sight down into the height map (`depth` in `SURFACES`, metres) and the sun's ray back up out of it. What the relief takes of the sun goes to the lighting in the parameter of the matt model (`RELIEF_SHADE`). Both fade out as a pixel grows past the stones. `uneven` adds soft humps to verges and gravel beds.

Turf is a layer of blades 4 to 10 cm tall. Close to the camera `standing` in [common.js](../src/render/common.js) follows the line of sight down through winding rows of upright blades (the `BLADES` painting, eight strips seen from the side), darker toward the foot, until it is closed or meets the ground (after Habel, Wimmer and Jeschke 2007). It ends where a blade is two or three pixels tall; beyond, the `GRASS` painting shows turf from above. The [blades](../src/world/vegetation/grass.js) of the mesh stand in it, several times as many to a tuft close to the camera (`CLOSE`), on every quality.

[The racing surface](../src/world/track/roadmesh.js) is well kept and recently laid: near black binder about paler stone, returning some 5% of the light, with the fine lines the screed and the rollers draw along the road, a racing line laid tyre by tyre as a sheaf of narrow streaks, and slight differences in tone between the paver's passes. It has no joints, cracks, dust or patches. These marks are visual only and do not change grip.

The ground's own hummocks are lit from the noise's coarse mips, never from the height of a texture, which is millimetres. In a [crown](../src/world/vegetation/shaders.js) the boughs differ in tone and the gaps between them are dark. The tone comes from the plant's own coordinates, so the impostor matches the mesh. Each leaf also carries how much of the sun reaches it through its own crown (`throughCrown`, in four bits of the model parameter, `leafParam`). The crown is taken as a ball of foliage that thins the light along its path. Beyond 40 to 150 m, where a shadow texel spans whole boughs, this shades the crown in place of the shadow maps. Sky light comes through a leaf from behind, greener than what its face returns. Broadleaf cards carry open sprays of true-size leaves with gaps between them. Their alpha test uses a threshold that varies over the leaf (`alphaCut`), so a crown keeps its share of sky at any distance. Against the sun, leaves and blades share a wide reflection lobe that grows with distance, because a pixel then holds many of them at many angles; a wet leaf keeps the narrow lobe of its film of water. The matt ground between them gives almost no glancing reflection. A leaf in the atlas has the hue of a scanned leaf and is greyed by `LEAF_GREY` to that of crowns in photographs. An impostor takes its tree's tint and its leaves' mean thickness as the mesh does (`LEAF_THIN`), so the shade does not change as one hands over to the other. The gusts that cross the woods run on over the grass at the same speed (`windGust`, `gustAt`).

[Trackside parts](../src/world/trackside/kit.js) share one modern style: pearl shells folded around graphite cores, with visible joints, ribs and base plates. They carry no decorative lights: a lamp belongs on something that lights, signals or displays. Signs on unlit parts of the lap glow at about 24 nits so they stay legible to an exposure adapted to the dark; full LED displays are used only where the venue is floodlit.

Light panels stand at every marshal post, before corners and on the side of the nearer barrier. The race sets them (`renderer.flag`): dark in normal running, yellow at 2 Hz while a car is stopped, green at the start and for eight seconds after a yellow. In the stadium sections they are cabinets of 0.97 m, sized after the FIA's Grade 1 panels; in the forest, plain panels of 1.0 × 0.8 m. Their exact positions are judgement, not survey.

## Clouds

The detail noise moves the surface of a [cumulus](../src/render/clouds.js) in and out by up to 210 m (`gRe`) instead of thinning its density, and clouds within a few kilometres get a finer octave. The clear preset in `main.js` is mostly open sky with a few heaps of cumulus. Medium traces the four pixels of a tile in turn, and the lighting pass averages them, so cloud edges show no checkerboard. The air in front of a cloud follows the sky model's own medium (`airTrans`), so a far cloud loses its blue before its red. Under a low sun the ridges shade the haze as well as the ground (`shaftVis`).

## Floodlit air

The fog grid stores scattering per metre. At 60 m a Medium slice spans over 8 m, enough to miss a
lamp's brightest region with a single jittered lookup. For a fixed emitter within two slice widths,
`airLamp` averages the source along the centre ray with four equal angular intervals. Their lengths
follow [Kulla and Fajardo, equations 5–7](https://fpsunflower.github.io/ckulla/data/egsr_2012_volume_paper.pdf).
The sampling distance includes a 1 m soft core. The weight undoes this change of variable so the cone,
phase function and inverse-square attenuation still set the brightness. Distant lights use the midpoint.

Surface shading reads integrated light and transmission at its depth. The sky uses the terminal slice,
filtered at three samples per cell along both axes. A one-cell box over the bilinear grid gives a quadratic
B-spline, evaluated with four filtered reads using the [paired weights in GPU Gems 2, chapter 20](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-20-fast-third-order-texture-filtering).

## Rain and suspended particles

[Rain](../src/render/rain.js) keeps its six size classes and world-space drop field. It adapts the wind curl and vertical pulse from [Afterlight](https://afterlight-piscine-des-ormes.openai.chatgpt.site/). Each drop’s velocity includes the derivative of its displacement. A streak is exposed for a broadcast camera’s 1/50 s at any frame rate and has the drop’s own coverage, its disc spread along that path and over the pixel and the blur circle, without a gain. A class is drawn as far off as its largest drop still covers 0.2% of a pixel (`reachOf`), or as much more as keeps the streaks within the tier (`faintest`). So single drops show near the lens, against the dark and beside lamps, and heavy rain is mainly the veil, the splashes and the spray. The projection test removes the blocked lamp’s contribution while preserving the sky. See [Garg and Nayar on rain streaks](https://cave.cs.columbia.edu/old/publications/pdfs/Garg_TOG06.pdf) and [Carnegie Mellon’s light interception experiment](https://www.cs.cmu.edu/~ILIM/projects/IL/smartHeadlight/index1.html).

[Tyre spray](../src/render/particles.js) uses road speed to calculate how much water passes under the tyre. Tread speed controls how finely it breaks up. The mean sizes increase from 40 and 250 µm at 70 m/s to about 70 and 435 µm below 7 m/s. A parcel samples a diameter within 28% of its class mean. Its extinction area follows 3 V / D, conserving water volume as the diameter changes. Large beads catch shorter, brighter highlights. A splash off moving bodywork inherits the surface motion. Sparks use the same Gaussian shutter integral as the rain streaks, evaluated per pixel. Each hot fragment cools from its own initial temperature, with its brightness limited across the entire trail to preserve soft edges.

The decreasing size trend follows [Otxoterena et al.](https://saemobilus.sae.org/articles/characterisation-variabilities-sprays-produced-tyres-rotating-wet-surfaces-2025-01-8763) and the [Vinnova spray study](https://www.vinnova.se/globalassets/mikrosajter/ffi/dokument/slutrapporter-ffi/slutrapporter-2025/2021-02580eng.pdf#page=67). The diameters, spread and speed limits are game tuning. The model holds diameter constant above race speed to bound extinction during wheelspin.

[Volumetric lighting](../src/render/volumetrics.js) accumulates the extinction of water, smoke and dust toward the light as well as toward the eye, following [GPU Gems on volume lighting](https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-39-volume-rendering-techniques). Five intervals sample up to 12 m toward each contributing light inside the visible grid. A wind-advected texture breaks up the smooth plumes. Low quality and mirrors draw sprites with projector visibility and omit the volume integration. The grid's own mist also scatters the light of the sky and the ground, so it does not darken a distance that no sun or lamp reaches.

The new spray pass separates the optical area of the continuous sheet from the individual ballistic drops that supply glints and impacts. It emits along the wheel’s travel within each frame, then normalizes the volume contributions over the grid in all three dimensions. Depth slices get thicker with distance, so the same puff has a different footprint at each depth. Seven levels, each half as fine across and down as the one before, take the puffs by size, so a puff the camera drives into fills the view at its true density. Only its share ahead of the camera counts. The [guide](ARCHITECTURE.md#12-known-limits-and-open-ends) lists the remaining limits.

## Wet roads and reflections

Medium evaluates screen reflections directly. High and Ultra trace misses in a second dispatch.
The [ray queue](../src/render/ssr.js) holds a 32-byte header and one 24-byte slot per pixel of a row
batch. Larger images use successive batches aligned to 16 rows so both parities and full-resolution
rough quads keep the same neighbours. Sealing each batch resets its producer count and advances the
row offset. The cumulative count survives until the next frame. Queue memory stays under 48 MiB.
The car poses share one storage binding, with all bodies followed by front wheels then rear wheels.
This fits the world and clearcoat passes within WebGPU’s eight storage buffers per stage.

A half-size reflection ray starts on an even scene pixel. On an odd coordinate the two neighbours carry equal
bilinear weights. The upsample fetches 1, 2 or 4 samples and weighs them by relative depth, normal and roughness.
It gathers the depth-only fallback at the same time. The trace marks lacquer with alpha −3, distinct from a skipped
ray (−1) and a miss (−2). After the temporal pass only lacquer retains a negative value. Both averages exclude it
without reading the material again. Lacquer has a separate full-size reflection at every tier that traces rays.

The [metric Gallaway equation in TII DN-GEO-03031, section 11.3.2](https://cdn.tii.ie/publications/DN-GEO-03031-11.pdf#page=92) relates rainfall, drainage length, slope and pavement texture. [The drainage of a circuit](../src/world/track/drainage.js) is worked out once at load: the run-off goes down the surveyed cross-falls and gradients in several directions at once ([Freeman 1991](https://doi.org/10.1016/0098-3004(91)90048-I)), over 13 lanes, so banked corners, dips and level stretches fill as their shape has it. Kerbs hold the water back between their gullies, and a road without a survey gets a crown. [The road shader](../src/world/track/roadmesh.js) turns that into a depth and subtracts the local texture. No pixel of it is half a mirror (`wetBed`): the stones' tops spread as the scan's heights do, so a share of the pixel lies under water and the rest is stone in a wet skin, each with a lobe of its own, and at a glancing angle the stones that stand out hide the water behind them. The water's face is as rough as the relief still showing through it, the rain beating on it and the gusts crossing it make it. Where the road is all but level the water stands in long smooth hollows of a millimetre; on a slope it is a sheet that thickens downhill and breaks into low roll waves (Balmforth & Mandre 2004). [The tyre emitters](../src/game/game.js) use the wheel positions and survey frame, with a mean texture depth of 0.71 mm. They include water within the texture, and on the line the cars have dried they meet the thinner film the road draws there (`lineFilm`). The entrained fractions are for 70 m/s. Stored wetness controls the transition to a drying road. The depth is that of steady rain; it does not follow a shower from minute to minute. Tyre grip uses each wheel's local wetness (`waterAt`). At speed in standing water, the drainage depth also shifts the onset of partial lift. The [tyre model](../src/sim/tire.js) bounds the inverse sixth-root correction to ±10% around the onset set by the tread and wear.

[Rain](../src/render/rain.js) drops 16,384 simulated drops ahead of the camera. Those that land feed the splash ring in the particle system, and within 14 m write position, age and strength to a 128 × 128 grid. Each quarter-metre cell keeps the strongest event. Nearby splashes and expanding ring normals share this record. Smaller distant ripples remain procedural. The wheel displacement map tilts reflections along the raised edges of the tyre tracks. The capillary wave packets use `ω² = (gk + σk³/ρ) tanh(kh)`. Group velocity moves the envelope independently of the crests, following [MIT’s interfacial phenomena notes](https://ocw.mit.edu/courses/18-357-interfacial-phenomena-fall-2010/04759cfc15c79928ca9f72a18b3864dd_MIT18_357F10_lec_all.pdf#page=80). Subpixel waves broaden the reflection.

On devices with at least 18 sampled textures per shader stage, [reflections](../src/render/ssr.js) sample this frame’s local scattering and extinction over eight intervals. Their lengths increase with distance from the reflector. The first sample stays close enough to pick up nearby spray even for rays that end at the sky. The visible volume fades at the view boundary. Its phase function still uses the primary view direction. A traced ray that lands on a wet road adds the sky mirrored in its film (`wetRoad`). The passes that gather noisy rays reach as far as the lobe does on the screen: along the plane of reflection, and across it less by the sine of the grazing angle, so a tree or a lamp stands in a wet road as a long narrow streak.

### Reflected bodywork

A binary shadow query can stop at any blocker. For returned radiance we need the nearest surface
even when several bounds overlap. Taking the first triangle could pick a seat through its shell or
a panel behind a wheel. In two sets of captured diffuse rays (499P at Sarthe and SF-26 at Arvenne),
changing the traversal corrected the material zone on 59,993 of 593,167 car intersections.
This excludes rays that missed the car or asked only whether a lamp was visible.

To isolate this effect, hold the view and previous radiance fixed and run the diffuse filter for
eight frames. For the 296 GT3 at Arvenne on a drying track, compare the 1080p linear lighting buffers
against closest hits with full precision boxes. The RGB error (root sum of squared differences divided
by the reference RGB norm) fell from 0.512% to 0.00023%. This check ends before the atmosphere and
display effects and uses the same eight directions in each version.

[World rays](../src/render/rtscene.js) traverse a fixed body tree and small trees for active wings.
Each moving tree uses its own hinge transform. Rotating rays into its rest frame keeps the geometry
shared across instances and avoids rebuilding the hierarchy. The [visibility cache](../src/render/ssr.js)
distinguishes endpoint poses within reach of a wing. During a transition the shader samples the
actual pose directly there. Panels outside the 1.2 m visibility radius of the swept bounds share
one entry throughout the motion.
For frequently reflected panels, each workgroup samples
four points with 16 [cosine-weighted directions](https://pbr-book.org/4ed/Sampling_Algorithms/Sampling_Multidimensional_Functions#Cosine-WeightedHemisphereSampling)
per point. The result is a distance-weighted estimate of how open the hemisphere is, with a 1.2 m cutoff
and a 15% floor for multiple scattering. Lighting, paint, wheel motion and other cars stay out of the cache.

The vertex normals use octahedral encoding with Y as the pole. The geometric face determines which
side emits secondary rays. Place the origin 0.1 mm above that face in local space and reject directions
below it. This follows the [geometric normal approach](https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error#RobustSpawnedRayOrigins)
with a fixed tolerance for car-scale coordinates. Only rays crossing from the detailed raster mesh to
the reduced mesh need the larger allowance for back faces.

The longest edge sets the number of divisions, one per 6 cm up to six. Interpolate three values towards
the corners of the resulting subtriangle and apply a smooth centroid correction that vanishes on its edges.
The cache tag and address identify the triangle, subtriangle, side and visibility of the cockpit glass.
A miss still traces two direct rays. Eight visits qualify a patch for the queue of 128 jobs per frame.
A full queue can delay an update, and a collision can require direct sampling. Neither can return a
different surface's visibility. Rebuilding the car hierarchy replaces the entire table.

## Water on the windscreen

In the RB17, **K** cycles through Auto, On and Off. Off finishes the half-stroke and parks at the centre. The camera uses the windscreen mesh and a depth test to keep water off the wheel, gloves, dashboard and roof. An open car can still have a wet visor. The cameras on the cars have a lens simulation of their own; the chase view is a broadcast camera's, hooded and dry. The door panes share 8,192 additional bead slots and move with their hinges. The glazing pass supplies surface normals and depth for the masks. Both convex side mirrors use a virtual eye whose axial and transverse offsets contract together.

The on-board lens and open-car visor use a separate 1,536-slot pool. Wind, speed and acceleration are projected onto the cover. The lens model groups captured spray below optical resolution. The collision radius briefly expands on impact, using the quarter-power dependence on Weber number from [Clanet et al.](https://doi.org/10.1017/S0022112004000904). That paper studies a particular impact regime. The splash cap, retention, coating response and pupil scale here are fitted approximations. The spread radius affects encounters only. It does not enlarge the settled bead or add water. The lens and visor remain available with lens flare off, including Low with motion blur off.

A visor bead sees a wide field through a tiny patch of water. A point sample can hit a lamp and
turn the whole bead white. The [lens shader](../src/render/lens.js) uses
[filtered importance sampling](https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-20-gpu-based-importance-sampling)
to estimate radiance over each ray’s solid angle. Let r be its radius in the transmitted disk.
For water with refractive index 4/3, the incident and outgoing angles are i = asin(3r/4) and
o = asin(r). The rotation is o − i. Each of the 32 samples represents a solid angle

    Ω = (π/32) (cos i − 0.75 cos o)² / (cos i cos o).

We tabulate direction, Ω and unpolarized Fresnel transmission once. A perspective camera with focal
lengths fx and fy in texture pixels sees Ω fx fy / z³ pixels, where z is the outgoing ray’s forward
cosine. Half the base-two logarithm of this area gives the mip level. A 2n+1 to n reduction splits
the boundary texel between neighbours to conserve the energy of small lights. The projected pupil
still sets each drop’s coverage.

The windscreen needs the result inside the window mask. It uses four directions at r² = 1/2
over the part of the pupil that can see through the drop. At this radius Ω is about 0.168 π/4.
We halve the filter width to limit colour bleeding across the edge of the window. Integrating
[unpolarized transmission](https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission)
over the exit disk gives 0.934, compared with 0.972 at the sample centres. The shader corrects
that difference for the full disk and fades the correction as the pupil clips the drop.
The first reduction to coarse colour weights each sample by the coverage of exterior glass.
Alpha carries the weight through all the levels. A lookup divides by this sum to keep the dark
interior from dimming a bright drop near the edge of the windscreen. Both camera paths use the
same four levels of filtered scene colour. Dry cameras skip the reductions.

The [blade](../src/world/cars/rb17/wiper.js) sweeps 32° either side of centre. Each of 25 stations tracks the curved glass while preserving the distance to its neighbour. Its cross-section and shading normal rotate together. The rigid arm attaches at the raised clip, including the sideways offset when the rubber rolls. To wipe a point, the solver interpolates the inner and outer contact radii at the angle that passed through it. This matters near the shoulder where the projected tip radius changes by about 33 mm. The arm and rubber geometry use the same poses in the game and in the inspection viewer.

[Rain striking the glass](../src/render/rainPhysics.js) uses the [Marshall–Palmer diameter distribution](https://journals.ametsoc.org/view/journals/apme/36/11/1520-0450_1997_036_1470_mrsdaz_2.0.co_2.xml) and [Gunn and Kinzer fall speeds](https://journals.ametsoc.org/doi/pdf/10.1175/1520-0469%281949%29006%3C0243%3ATTVOFF%3E2.0.CO%3B2). For diameter D in mm and rainfall R in mm/h, the spectrum is proportional to `8000 exp(−4.1 R^(−0.21) D)`. Its scale is normalized so a stationary horizontal square metre receives exactly `R × 10⁶ / 3600` µL/s. For an outward pane normal n and terminal speed v, each band arrives at a rate proportional to `max(0, (car velocity − wind) · n + v n.y)`. The projected area is a flat approximation to the canopy. Incident rain sticks until the water moves, evaporates or is wiped. Breakup on impact and aerodynamic deflection of raindrops around the body remain approximations.

The solver integrates number and volume separately in 32 bands from 0.3 to 6 mm. It carries fractional arrivals to the next frame. The volume per drop sets the footprint of a spherical cap with height 0.8 times its base radius. Only coalescence increases an existing cap’s volume. The 0.1–0.3 mm population contributes optical area and depth. A reset starts with half a wiper cycle of exposure. A drop landing after the blade has passed survives.

[Windscreen](../src/render/windscreen.js) exchanges water between three representations on the GPU.

1. **Beads.** A pool of 24,576 caps reserves 96 slots for tip runoff. When full, it prioritizes larger arrivals and transfers the unresolved volume into the mobile film. Gravity, wind relative to the car, acceleration and surface wetting govern motion. The retention force follows the contact line. A moving or recently wetted bead depins more easily. Only mutually selected neighbours merge, conserving their combined volume. A sliding bead gives up volume to its trail. The model follows the sliding, holding and climbing regimes in [research on inclined windshields](https://www.mdpi.com/2076-3417/14/9/3763).
2. **Film.** A 512 × 512 half-float map stores wetting history, fine mist depth, unresolved bead depth and mobile water depth. The depth follows a thin-film approximation to viscous incompressible flow. See [Diez and Kondic on thin films](https://harp.njit.edu/~kondic/thin_films/JCP_lub2002.pdf#page=3) and [air shear over thin water films](https://www.sciencedirect.com/science/article/abs/pii/S0045793008000881). In SI units the depth-averaged velocity is approximately `h² (a − ∇P) / (3ν) + hτ / (2μ)`. Here `P` is hydrostatic and capillary pressure divided by water density, `τ` is air stress, and `a` includes gravity and vehicle acceleration in the plane. A cell loses the volume its neighbours receive. The outer edges drain, and evaporation removes water. A flux limiter keeps depths nonnegative. It slows very fast films on coarse time steps. Individual fast beads can cross many cells per step.
3. **Blade.** Sixty-four sections receive the caps and surface water that the rubber crosses between two actual poses. Damped flow along the blade includes centrifugal acceleration and projected gravity. The inner end drains to the cowl. The outer end holds a small reservoir and sheds beads beyond the moving tip with both radial and tangential velocity. A residual film passes through contact, increasing with local speed. On reversal, each section deposits a fraction of its load on the former leading side. A dry stroke cannot generate a ridge. The mechanisms draw on [Fabrice Deleau’s experiments, figures 105–106](https://bibliotheque.ec-lyon.fr/documents/fdeleau.pdf#page=113) and the [combined grid and particle approach for windscreen wipers](https://www.jstage.jst.go.jp/article/ieejeiss/129/12/129_12_2152/_article/-char/en).

The 84% reversal fraction, detachment threshold, assumed contact angle, surface coefficients and exposure response are tuning choices. The glass is parameterized in the spindle plane. The simulation does not resolve the surrounding air as a second fluid or model deformation of the blade edge under pressure. The wiper geometry itself follows the curved canopy.

With volumetric spray enabled, the glass samples the water channel ahead of the car at three positions across the wake and six depths. For interception the solver estimates equal extinction from 40 and 250 µm populations, converts that extinction back to liquid volume and estimates the fraction hitting the pane as `St / (1 + St)`. Here St is the estimated stopping distance divided by the glass length, using [Schiller–Naumann drag](https://pure.tue.nl/ws/portalfiles/portal/4012571/904457174095159.pdf#page=51). The population split and collection efficiency are approximations. This links reduced visibility in the headlights to the water arriving on the pane. Low quality uses an estimate from the nearby cars. The drop shader accounts for the glass rake, refraction at the water surface, internal reflection near the rim and a finite pupil. It rejects samples on cockpit geometry. A local area light approximates spill from the wheel display and shift strip.

Seen from the driver's seat, the pane itself stays in the picture (`fs_inside` in [cars.js](../src/render/cars.js)). It takes the tint of its thickness along the line of sight, and mirrors the cabin from both faces. The reflected ray is walked across the pixels of the lit picture, in even steps. Where it passes close behind a visible edge, that edge stands for what it hides, and the answer fades as the gap grows. What is off the screen falls back to the dark lining. The light that enters the cabin is not tinted; only the view through the pane is.

## Water on the bodywork

[bodyWater.js](../src/render/bodyWater.js) simulates the followed car. Its body unfolds into four orthographic charts (top, right, left, front) with film texels of 5 mm. Up to 32,768 drops live in the car's own axes. They land where the shelter pass says rain can reach, and stand as long as the air and gravity pull less than the contact line holds. Above that they run, sweep up the film in their path, merge through a hash grid of 2 cm cells, and leave over the trailing edges. A millimetre bead stands at 90 km/h and runs at 300 km/h, so at speed only fine beads and thin running streaks remain, apart from what sits in the lee.

Every other car, and every mirror view, is shaded from the same balance of forces without the histories of its drops. Beads smaller than a pixel widen the coat's highlight instead of being drawn as noise. The wind over the body is an estimate from the shape's slope and the car's speed, not a flow solution.

## Regression checks

Run `npm run build`, `npm run check` and `npm test`. With Chrome and WebGPU available, `node tools/lenscheck.mjs Alpenglow.html high` checks filled pixels, composition, water on the moving door, road impact ages and a 30-second lens simulation. Use `high ferrari_sf26` to test the visor.

The Chrome/WebGPU checks `node tools/glasscheck.mjs` and `node tools/spraycheck.mjs` read back the GPU state in isolated test pages. The former checks the incident size distribution, overflow volume, dry wiping, pickup near the curved tip, release, runoff, bead merging and film drainage. The latter moves a puff through 17 positions across a grid slice near 40 m and checks its integrated optical area. For a visual check compare the RB17 under pit lights and on the unlit straight with a second car about 18 m ahead. Its shadow should track both lamps. Turn the beams off and check the lens, then return to Auto and cross sunset. Check an F1 car at night for stray beams and an enclosed cockpit for mirror and glass alignment.

In rain, follow a second RB17 down the same straight. Look for darker spray behind an obstruction, brief streaks traversing the beam and red reflections that still leave both tail lamps distinct. Check a stationary car under floodlights, then a moving chase view. Compare Low with temporal AA and High or Ultra with FSR. Verify the cockpit keeps spray outside the glass and that light guides and cores switch off together.
