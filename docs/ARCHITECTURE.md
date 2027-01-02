# Architecture

Read this before changing something you do not know yet. It says what runs in which order, who owns what, and which
odd-looking code is there on purpose. The code is the truth: when this file and the code differ, fix this file.

Other guides, not repeated here: [lighting, rain and water](LIGHTING.md), [performance](PERFORMANCE.md),
[multiplayer](MULTIPLAYER.md), [the RB17 model](RB17.md), [the Arête GT3](ARETE.md), [the tools](../tools/README.md),
[circuit reconstruction](../tools/reconstruction/README.md) and the [README](../README.md) for play.

## 1. The project

Alpenglow is a WebGPU racing game in plain ES modules, without a framework or a run-time dependency.
`tools/build.mjs` bundles `src/` into one file, `Alpenglow.html`, which is committed and runs from `file://`.
The same file carries the race server.

```sh
npm ci                                       # development dependencies, including the offline mesh simplifier
npm run build                                # stale models -> src/assets/, src/ -> Alpenglow.html
npm run check                                # fails if a model's asset or Alpenglow.html is out of date
node tools/bake.mjs                          # rebuild stale car and driver assets
node tools/bake.mjs --compact                # optional model compression, see tools/README.md
node tools/build.mjs --compact               # optional code compression, same runtime and version
npm test                                     # node --test: races in Node, GPU classes on mock devices, no browser
node tools/build.mjs --split <dir>           # split build
npm run serve                                # race server on http://localhost:8642
```

- **Bundle.** Each module becomes a function in a registry. Runs of modules are deflated into blocks by reader: `shared`
  (page, server) and `client` (page). Blocks and assets are
  printable ASCII using 13 bits per pair of base-91 digits. The assets are compressed already, so the build does not deflate them again.
- **Version.** The page shows when it was built, as day/month/year/hour/minute, while loading and in the menus. A build that
  changes nothing keeps the old date, `--check` ignores it, and `--date` gives two builds the same one.
- **Module rules.** Imports are single lines at column 0 with named imports. A module has at most one `export { … };`,
  as its last line. No top-level `await` and no `import.meta`. The build rejects anything else. `src/core/assets.js`
  is the exception: the page gets a generated replacement.
- **Assets.** `assetBytes('name.bin')` reads a file of `src/assets/`. The build embeds only files that a module names in
  quotes, so a computed name is not found. In the single file each asset can be read once; its reader keeps the result.
- **Baked models.** What is the same at every start is worked out once, by `tools/bake.mjs`: it runs the generators of the cars
  drawn in code and of the driver's figure, reads the scanned cars (`tools/cars/`), and writes one asset each. `stamps.json` in
  `tools/bake/` holds a hash of each model's sources (a generator or scan and all that it and the tool import), so a change
  to any of them, even to a comment, asks for a new bake; the build does it. The page has no generator in it: nothing that
  `main.js` reaches may import one. A new number per car goes in the generator's model; `bake.mjs` keeps every key it does not know.
- **Split build.** `--split <dir>` writes a small `index.html` and `assets/NAME.txt` beside it. It is single-player, needs
  a web server, and does not go with `--check`.
- **Browser checks** need Playwright and Chrome: `tools/smoke.mjs`, `screens.mjs`, `menucheck.mjs`, `lenscheck.mjs`,
  `glasscheck.mjs`, `spraycheck.mjs`, `graphicsbench.mjs`. CI runs `check` and `test`; smoke and screens start by hand.
- **Developer hooks.** On localhost `window.__ag` is the `app` object, with free camera, contact sheets, GPU timing,
  `devRace` and `tick` from `src/devhooks.js`. For a capture set `renderer.post.tweak.rateUp` and `rateDown` to 500: the exposure settles at once.

Node tests exercise input and resource selection with mock devices. Run the built game to validate real
shader compilation, the main loop and the scene transitions. For software-only browser checks set
`SOFTWARE_GPU=1` and optionally `CHROMIUM_PATH`.

## 2. Map of `src/`

| Path | What it holds |
| --- | --- |
| `main.js` | Boot, worlds, the frame loop, weather to sky, the audio feed, game flow |
| `devhooks.js`, `index.html` | Localhost hooks; the page shell, CSS variables and pre-boot screen |
| `core/` | Maths, legacy base-85 and inflate, assets, storage (`store.js`), sun path (`sun.js`), long work in pieces (`pieces.js`), the reader of baked meshes (`mesh.js`) |
| `gpu/device.js` | Device, limits, cached shaders, pipelines and samplers, pass helpers, allocation scope |
| `sim/` | Race and rules (`race.js`), the Le Mans start (`lemans.js`), car against car (`contact.js`), car physics (`vehicle.js`, `tire.js`, `params.js`), aids, rivals (`ai.js`), racing line, tyres, weather |
| `game/` | `game.js` joins race, cars, lights, particles and camera; also input, gamepad vibration, cameras, season, profile, trial, engineer, online flow; the studio (`studio.js`, `studiocamera.js`), the ways out of it and onto the grid (`driveout.js`, `openingshot.js`; `shot.js` has the camera place where the one hands over to the other), what the garage says of a car (`carfacts.js`) |
| `net/` | Wire format, car-state codec, client. The server is in `server/` at the repository root |
| `audio/` | `audio.js` packs parameters, `kernel.js` synthesises every sound, `surroundings.js` knows what echoes where |
| `ui/` | `ui.js` the screens, menus' pages, banner and keys; `hud.js` the HUD, `minimap.js` its map, `onboard.js` the wheel's display; `lobby.js` Multiplayer; `settings.js` the settings table; `browse.js` with its two pages `garage.js` and `tracks.js`, `relief.js` draws the circuits there; CSS as strings, sized in rem |
| `world/track/` | `Track` queries, surveyed roads, road mesh and shader, ground pages |
| `world/terrain/` | GPU land generation, erosion, the CPU sampler, the terrain renderer; `grounds.js` levels and paves the land around the venues |
| `world/vegetation/` | Tree growth, foliage atlas, placement, culling, impostors; `grass.js` for the verges, `meadow.js` for the open ground behind the barriers |
| `world/trackside/` | Barriers, stands, bridges, signs, crews. `placing.js` says where the venue's buildings stand (the terrain reads it too), `pitbuilding.js`, `garages.js` and `pitwall.js` make the pits, `stadium.js` the rest of the stadium section, `venuelife.js` the car parks and the paddock, `lodge.js` the house planned at Eau Rouge, `kit.js` the shared modern parts |
| `world/circuits/` | One definition per circuit: environment, venue, signs, and Val d'Arvenne's layout; `shape.js` reads the outlines of all of them (`outlines.js`, written by `tools/outlines.mjs`) |
| `world/people/` | The driver's figure (cloth, gear, helmet, harness: baked), rig, inverse kinematics, run and climb-in |
| `world/cars/` | Definitions of the scanned cars and (`coded.js`) of those drawn in code; the generators of the latter, which only `tools/bake.mjs` runs |
| `world/carslot.js`, `carassets.js` | The car model contract (`ZONE`, rig and aero channels); loading of all baked models |
| `world/geom.js` | Vector helpers and `GeomBuilder` for trackside meshes |
| `render/renderer.js` | The frame: view uniforms, pass order, shadow drawing, quality switches |
| `render/common.js` | Formats, view layout (`V`), `MODEL` ids, vertex layout, shared WGSL |
| `render/quality.js` | Tiers, pixel budgets, Auto |
| `render/` light | `lighting.js`, `lights.js`, `headlights.js`, `shadows.js`, `carProfile.js`, `carshade.js`, `reflectance.js`, `ssao.js`, `gi.js`, `ddgi.js`, `ssr.js`, `surroundings.js`, `rtscene.js` with `bvh.js` |
| `render/` sky, air | `atmosphere.js`, `clouds.js`, `farfield.js`, `volumetrics.js`, `airflow.js`, `lightning.js` |
| `render/` water, particles | `world/track/drainage.js`, `rain.js`, `rainPhysics.js`, `windscreen.js`, `bodyWater.js`, `particles.js`, `tracks.js` |
| `render/` objects | `cars.js`, `carsurface.js`, `carlivery.js`, `heattint.js`, `tyremarks.js`, `tyreshape.js` (a loaded tyre), `carlod.js`, `coverage.js`, `cabinMotion.js`, `people.js`, `static.js`, `crowdatlas.js`, `mirrors.js`, `textures.js`, `materials.js`, `fardepth.js`, `studioroom.js` |
| `render/` display | `post.js`, `fsr3.js`, `heat.js`, `localexposure.js`, `cameraResponse.js`, `paused.js` |

## 3. One frame

`loop` in `main.js` runs on every display tick and decides whether to start a frame (`schedule`). Where the GPU is slower
than the display, the end of a frame on the GPU decides too, or each frame would wait for a tick it has missed. If the GPU
is still busy, the next frame starts about 4 ms before the GPU should be free, so the controls are read late. Two frames
are in flight. Some browsers report a finished frame late, or once per refresh. The queue then looks full while the GPU
stands idle, so the pacer tries every few seconds whether starting early, with a third frame in flight, makes more frames,
and gives up its wait only for as long as it does (`PACE` in `quality.js`, `app.maxInflight` the ceiling). A frame started in a tick steps to the display's own time for it, not to the moment the callback ran
(`tick`); a late frame and a network race use `performance.now()`. `startFrame` then runs:

1. `flowTick` (`menuTick` with no race): polls input, drives menus and prompts, turns race events into messages and sounds, opens the results.
2. `PausedFrames.reuse` lets a paused offline race or a still, reduced-motion showroom settle. The circuit selector draws its own map over an opaque background and skips the room.
3. `frame`: resize, lightning, rubber line, then
   `online.update` → `Game.update` → `weatherFrame` → `ui.update` → water on lens and glass → `Renderer.render`.
4. `feedAudio`, then `adaptScale` (Auto quality).

`Game.update`, in order: race step (or a flashback step), race events, particle emitters, a pose for every car and visible
driver, camera, car instances and dirt, dynamic lamps, marshal flag, time of day, delta trace.

`Renderer.render` records everything into one command encoder, or two when mirrors are drawn. In order:

| Step | Owner | Notes |
| --- | --- | --- |
| Reset checks, projection, jitter, camera-cut test | `renderer.js` | A clock jump also resets the probes |
| Sun horizon map, sky tables, cloud panorama and shadow, environment probe | `farfield.js`, `atmosphere.js`, `clouds.js` | Tables only when their inputs change; probe faces in turn |
| Exposure estimate and pre-exposure, view uniform | `renderer.js` | Uses the meter's read-back from an earlier frame |
| Rain-occlusion map | `renderer.js` | Once per world, on the first wet frame |
| Wheel marks and water film | `tracks.js` | Wet frames alternate two film maps and scissor the solve to disturbed water |
| `prepare` on each drawable | drawables | Culling, detail levels, uploads, compute culls |
| Sun or moon cascades | `shadows.js`, `renderer.js` | Keep static depths between updates. Save and restore only tiles touched by moving casters |
| Headlamp depth maps | `headlights.js` | The followed car's lamps only |
| Mirror plan | `mirrors.js` | Before the particles, which light what the mirrors see |
| Particles, splash simulation, spray grid | `particles.js`, `rain.js` | `onBeforeVolume` hook |
| Froxel light | `volumetrics.js` | Medium and up |
| `gbuffer` | drawables | Cars first, then road, scene, trees, terrain and people |
| Crown depth, far-depth pyramid | `trees.js`, `fardepth.js` | This frame's parked cars, tufts and rain, next frame's trees |
| `tuft-cull` and `tufts` | `tufts.js`, `parkedcars.js` | Check parked cars, verges and meadows together, then draw into the loaded G-buffer |
| Headlamp bounce grid, glass prepass | `headlights.js`, `windscreen.js` | |
| Mirror views | `mirrors.js` | After the first encoder is submitted |
| Ambient occlusion, clouds | `ssao.js`, `clouds.js` | Low takes its clouds from the panorama |
| Reflections, then traced diffuse light | `ssr.js` | Screen reflections and car diffuse rays from Medium up. World reflections from High up |
| Probe update, diffuse light at half resolution | `ddgi.js`, `gi.js` | |
| `lighting`, then `atmosphere` | `lighting.js` | Lit surfaces; then sky, lake, haze, clouds, froxels |
| Rain field | `rain.js` | `onBeforeTransparent` hook |
| `transparent` | hooks in `main.js` | Mirror glass, fences, glazing, lightning, particles |
| Post chain | `post.js` | See section 10 |

**Drawables.** The renderer knows them only by what they implement: `prepare`, `draw(pass, kind, viewIndex, view)`, and
optionally `cullView`, `cullGround`, `drawLamp`, `finishDepth`, `skipMirror`, `dynamicShadow`, `rainCaster`.

**G-buffer.** Four colour attachments use 16 bytes per scene pixel. Reversed `depth32float` uses four more. Sky depth is zero.
`packSurface` in `common.js` writes cars and belted drivers. `packG` calls it with −1 for the world. Read with `surfaceNormal`, `metalness`, `surfaceModel` and `surfaceCar`, including in mirrors.

| Attachment | Format | Channels |
| --- | --- | --- |
| Albedo | `rgba8unorm-srgb` | Linear RGB stored as sRGB. Alpha holds 7-bit metallic |
| Normal | `rgba8unorm` | Octahedral X and Y high bytes, roughness, two low nibbles (12 bits per axis) |
| Material | `rgba8unorm` | Tag, model parameter (two four-bit numbers on leaves, `leafParam`), sky visibility, cavity depth or log emission |
| Velocity | `rg16float` | Current minus previous UV, with projection jitter removed |

Bit 6 marks emitters. In the low six bits, codes 0–7 are world models, 8–23 group lit and coated
world surfaces by metal content, and 24–63 identify the 20 cars with one bit for the coat. The lighting
pass maps that index to the compact list of nearby occluders. Reflection rays use the actual surfaces at
both ends of a screen hit. The diffuse filter also rejects samples from other cars during reprojection and
spatial filtering. Its half-resolution `rg32uint` history stores the octahedral normal (11 bits per axis),
car index and age (5 bits each) in one word and two half-precision standard deviations in the other.
Positive view depth in the matching radiance texture validates this record.
Probes capture large obstacles. To keep creases, joints and treads under indirect light, store one minus their
visibility separately in alpha and combine it with contact AO before [diffuse multibounce](https://www.activision.com/cdn/research/Practical_Real_Time_Strategies_for_Accurate_Indirect_Occlusion_NEW%20VERSION_COLOR.pdf).
Emitters reuse alpha for log intensity tinted by albedo, folding any cavity into sky visibility.
Near tree impostors set bit 7 of both the tag and albedo alpha. Their remaining bits and the alpha byte store
22 bits of crown depth. `finishDepth` resolves the winning fragments. HDR targets and the froxel grid store
pre-exposed radiance. `froxelLight` reads the grid in nits. Sky pixels read the prefiltered end of
the grid directly in pre-exposed units. The atmosphere vertex shader samples the zenith irradiance
so the fragment stage still fits in 16 textures.

## 4. The studio and loading a circuit

**The title has no circuit.** The page opens on the player's car in the studio, and a circuit is built only when a race on it
starts. Back at the title it is released again: `noCircuit` destroys the world and gives the renderer a tiny stand-in terrain
(`noTerrain`), `dropTrack` and `releaseCircuit` let the survey data go. `app.world` and `app.game` are null there. On
localhost, `__ag.switchCircuit(id)` builds a circuit without a race of the player's, for the tools.

**The studio** (`studioroom.js`, `game/studio.js`) is a closed round room at a height of 1500 m, drawn by the renderer like any
world: `renderer.setRoom` puts its drawables, ray-tracing tree and light in the place of the circuit's. Its light is worked out
once in JavaScript, separately for each panel (`roomCube`), so panels can be lit one by one (`relit`). There is one room: the slide
from car to car moves the camera out at one side and in at the other, behind a dark band.

**One scale.** The garage's lens and distance follow from the screen and the longest car (`StudioCamera`), and a circuit's relief
is drawn in the scale it fits in whichever way it is turned (`Relief`). So nothing grows or shrinks while either is turned, nor
from car to car.

**To the grid.** `goRacing` starts the garage exit while `buildWorld` loads the circuit. `DriveOut` lights
panels using the estimated cost of each stage and opens the shutter when the remaining work should
fit the drive to the door. `Game.prepare` builds the field, racing lines and pace plan in pieces while the
garage remains visible. `Game.enter` switches the renderer and instruments together at the flare. `Game.start`
runs both steps synchronously for restarts, network sessions and tools. A cockpit or other onboard start goes
straight to the selected camera. A restart also opens in the selected view. Time trials and qualifying
can show a second card with the times to beat. Reduced motion replaces the film with a loading screen.

`OpeningShot` moves from the exit pose to chase view. Skipping shortens the remaining move to at most
0.6 s. A quintic carries the current speed and acceleration through the change and ends at rest
([Flash and Hogan, 1985](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985), Appendix A).
Keep the selected mount at handoff. A rear view or camera change ends the move immediately.

**Room for the pictures** (`core/pieces.js`). The long steps of a build are jobs, generators that yield every millisecond or so,
and `inPieces` lets the browser draw after each `pace.piece` of work: 5 ms while a film runs or the title is up, no limit where
nothing moves. A new step that takes longer than a few milliseconds should be one too. What the next race needs in any case is
made the same way while the title stands still (`readAhead`): the way out of the garage, the trees as they grow, and the survey of
the circuit selected, which is let go again if another is raced on.

The circuit worker inflates the survey, terrain and masks, restores the measured mesh and builds its tyre index.
It transfers the completed arrays to the main thread. Both Nürburgring layouts share the landscape. A blocked
worker or the Node server uses the same decoders locally. The [packing guide](../tools/reconstruction/README.md)
describes the reversible geometry and terrain predictors.

**Scene transitions.** The drive out of the garage covers loading. `app.flash` carries its final light
into the first race frames. Other starts and the return to the title use `ui.cover`. Each submission
captures the current `ui.reveal` callback. Two GPU completions open the picture, or one with reduced
motion. Starting another transition, opening a menu over the scene or displaying an error invalidates
the old callback. Keep menu input responsive even when a new scene is still building.

`buildWorld(id)` makes everything that belongs to a circuit: survey data, `Track`, map, terrain, road, trackside and its ray
tracing tree, lamps, signs, trees, grass. While it runs, `gpu.scope` is an array that records every new buffer and
texture; `disposeWorld` destroys that list. So anything created during a build that must outlive the world has to go
through `unscoped()`.

Immutable shaders, layouts, pipelines and samplers live on the device. Circuit dimensions and survey
projections belong in uniforms. Cache keys include the module and explicit layout identities. World
buffers, textures and bind groups stay outside the cache. `gbufferPipeline` supplies the common
attachments, reversed depth and winding for opaque geometry.

`gpu/device.js` links shared WGSL once per module. Use named entry points, `@group(n) @binding(i)`
in that order and distinct names for resources and locals. The linker walks the calls from each
attributed function, skips unreachable helpers and unions both stages' bindings for automatic layouts.
Use `entryBindGroup` for a sparse subset of a common table and `layoutGroup` for explicit layouts.
Index both by binding number. In `render/bindings.js`, `bindings` expands an ordered
resource list into the same declarations at shader creation. Use WGSL identifiers for keys
and `null` to reserve a slot for a separate fragment or an optional feature. Reuse the
shared light and shadow slots to keep their order consistent.

`installWorld` orders the drawables and makes a new `Game`. `switchCircuit` keeps only the latest request. The renderer, cars, people, particles, rain, input, audio and
UI live for the whole page. `boot` starts them side by side: none may wait for another in its `init`. The world's own parts
wait only for what they read (`together`).

## 5. Simulation and race

- **Clock.** `Race.step` advances the rigid body, suspension and contact patches at 360 Hz. The AI updates its
  controls every fourth tick and plans every twelfth. Compound wear and temperatures update at 90 Hz.
  `race.alpha` interpolates the two latest states for drawing. The browser, tools and server use the same solver.
- **Input.** `input.js` queues key transitions in timestamp order. The steering and pedal filters advance to
  each physics tick, including input changes between ticks. This keeps a held key consistent as rendering
  cadence changes. See [Fix Your Timestep](https://gafferongames.com/post/fix_your_timestep/).
- **Roles.** In `solo` the game runs the whole field. The `host` owns rivals, rules and timing. A `client`
  simulates its own car once the server hands over control.
- **One car step.** `Car.step` applies driver aids and gears, resolves contacts, suspension and tyre forces,
  computes powertrain, brakes, aero and floor contact, integrates motion and updates lap position.
  `collideWalls` follows each car's step, then the field resolves car contacts.
- **Aids and tyre.** The steering limit and stability control take their grip from `_latGrip`, which follows the fitted set (`car.tyres.k`) and the water
  under the wheels (`wetK`).
- **Tyre lag.** The lateral relaxation length shortens as the tyre slides, so a slide answers the wheel sooner.
- **Sliding grip.** Past its peak a tyre holds less the faster it slides over the road, down to about 0.72 of the peak for a locked
  wheel at speed (`SLIDE_LOSS` in `tire.js`).
- **Grip in the wet.** Each wheel has the water of its own place on the road (`waterAt` in `weather.js`): the dry line grips, painted
  kerbs are slippery, and in standing water a tyre aquaplanes from a speed that its tread sets (`wetRoadGrip`).
- **Car against car.** Two boxes in plan with round corners (`CORNER_R`), so a corner glances off a corner. The rebound shrinks
  as the closing speed grows (`rebound`). `contactImpulse` follows the planar friction path through sliding, sticking
  or slip reversal. It solves normal and tangential impulses together to keep the chosen separation speed at an
  off-centre hit. A tyre wall returns 30% of the usual rebound. See
  [Mirtich and Canny, sections 4.3–4.4](https://graphics.stanford.edu/courses/cs468-03-winter/Papers/ibds.pdf)
  for the friction construction. The game specifies rebound by speed.
- **Ground.** Physics asks `Track.surface` and `Track.vehiclePosition`, never the terrain sampler. Surveyed circuits answer from
  triangles; Val d'Arvenne answers with formulas per station, which must match its road mesh (the ends of kerb runs, gravel
  beds).
- **Walls.** Surveyed circuits test the car's box against wall segments, and its corners against steep ground. Val d'Arvenne
  tests four corners against the wall offset at each station.
- **Starts.** `race.js` handles the grid, rolling field and Le Mans start. The pace planner finds the lowest safe
  speed over the length of the field with a sliding minimum, then limits acceleration and braking.
  A lap before a standing start uses `formation.js`. Distance along a cubic B-spline keeps cars apart through
  hairpins. Four terrain samples per car per knot give pitch, bank and wheel travel. Rear-axle curvature sets
  separate wheel speeds and steering angles using [Snider section 3.1](https://www.ri.cmu.edu/pub_files/2009/2/Automatic_Steering_Methods_for_Autonomous_Automobile_Path_Tracking.pdf).
  The path leads back to each marked box. During this lap the path sets motion. The calculated pedal loads
  drive sound and instruments. Cars forming for a rolling start use the ordinary driving solver.
- **Flying laps.** The circuit's `flyingDistance` puts the driver on a gentle approach. An explicit distance
  overrides it. `placement.js` aligns velocity to the line, estimates the slip angle, and solves static
  heave, roll and pitch with spring and tyre rates in series ([Rouelle, Bar Talk](https://optimumg.com/bar-talk/)).
  `RacingLine.flyingSpeed` allows 80 ms for brake application and checks the bank under all tyres and through
  turn-in. The normal dynamics run from the first tick. The timing line stays at station zero.
- **Rivals.** One `RacingLine` per car class. Every driver's speed plan is blended from profiles at the ends of the field's
  range of grip and braking. `AIDriver` works in three stages: `_look` (whom it follows, who is alongside, what is in the way),
  `_race` (pass, go round, defend, give way) and `_drive` (steering and pedals, every tick; the first two at a third of that).
  A car's path is the racing line moved over by one `offset`; cars side by side bound each other's.
- **Weather** is a function of seed and clock (`Weather.sample`). The race takes its grip from it; `applySky` in `main.js`
  turns the same sample into cloud, haze, rain and wetness.
- **Not in the game:** pit stops, a safety car, damage. The pit road can be driven.
- **Records.** `SessionRecord` enters a finished session once into season, driver's card and trial trace.

## 6. Networking

The server holds one room. Each machine simulates the car it drives; the server simulates the rivals and runs the rules.

- `src/net/carstate.js` lists every field of a car's state once, with wire type and unit. Encode, decode, read and write
  walk that list. To send something new, add a row and raise `PROTOCOL` in `protocol.js`.
- A person's car state is relayed as it arrives and is not repeated in snapshots. Snapshots carry the server's own cars.
- Other cars are drawn where they are now: predicted from the newest state, with corrections faded out.
- A page and a server with different protocols refuse each other. Update them together.

[MULTIPLAYER.md](MULTIPLAYER.md) has the rates, limits and trust rules.

## 7. Cars and people

**Models.** The Ferrari SF-26, 499P and 296 GT3 use imported geometry. The 296 uses only the shape and gets its
paint from `LIVERIES` in `carlivery.js`. The RB17 and the Arête GT3 come from procedural generators. All five go
through the same bake. Each vertex carries a material zone (`ZONE`) and a rig part. The contract lives at the top
of `carslot.js`. `Cars` generates a shader module for each rig.

Before simplification, `tools/bake/bodywork.mjs` identifies connected patches in each scan.
The 296 and 499P separate bare carbon fittings from painted bodywork. Hold the lamp openings at
reduced detail so the rim cannot close over the emitters. For the SF-26, attach stays and tips to
their moving element, leave the endplates fixed and fit the 24 wing deflection targets against the
surface normals of their local elements. The target positions move with the corresponding flap.

**Detail.** The bake uses [meshoptimizer](https://github.com/zeux/meshoptimizer#simplification) to collapse
edges, accounting for normal and texture error. All detail levels index the same vertices. The simplifier runs
only during the build. `tools/bake/lods.mjs` protects seams between moving parts, retains an anchor face for
each material on each part, and sets small instruments and lights aside before simplification. The closest
reduced mesh keeps all optical faces and skips component pruning.

| Main view | Body triangle target | Triangles per wheel |
|---|---:|---:|
| Camera car and nearest opponents | Original | Original |
| Other close opponents | 42% of original, up to 198,000 | Original |
| Medium | 34,000 | 4,700 |
| Distant | 9,600 | 1,775 |

Bodies over 180,000 faces get the extra close level. `carlod.js` uses distance and projected size at output
resolution. The 300 ms blend can reverse direction and uses complementary pixels of a 4 × 4 Bayer tile.
The renderer omits an empty draw at either end of a transition, and draws identical wheels only once.
Mirrors and lamp depth maps select detail independently.

With `indirect-first-instance`, `coverage.js` rejects triangles of dense rigid bodies and loaded tyres whose
projected bounds cannot cover a pixel centre, including any samples excluded by that draw's fade. The compute
pass packs the 16-bit exclusion mask above the pose offset. It dispatches once per mesh across its instances.
The camera car's rigid shell keeps source order with a bit mask, scan and scatter to keep depth ties stable.
The index pool and mask grow to 64 MiB in total. A draw that cannot fit uses its original indices.

For the driver's view, `cabinIndices` clips the rigid body list at upload. It rejects a triangle only when one plane
excludes all three vertices. It groups 32 triangles at a time for vertex reuse and orders close groups front to back
in 5 cm bands, following [Sander, Nehab & Barczak](https://w3.impa.br/~diego/publications/SanNehBar07.pdf). More
distant groups keep their original order to limit depth ties. At draw time the eye and all four jittered corner rays
must lie inside the cone in car space. Otherwise the full body is available in the same buffer. Moving parts, other
views and shadows always use their regular paths.

**Liveries** (`carlivery.js`). A model either has a paint map or gets its colours from regions laid out in metres. Numbers and
sponsor names (all invented) are laid over both from one sheet; `setNumber` gives each car its own. Keep real marks out.
Bare carbon is a dark grey metal under a thin clear skin, as graphite is, with its weave only within reach of it; what a part of a scan
is made of is read back from the colour in its picture (`carsurface.js`).
The exhausts take their straw and bronze from the thickness of the oxide on a hot nickel-chromium alloy (`heattint.js`), a table
worked out from measured optical constants. A model's `anchors.exhausts` must lie on the lips of its pipes.
A pop's flame is a volume of glowing soot torn by noise that rides with the gas, followed along each pixel's ray (`particles.js`,
kind 8). `Game._flame` places it anew at the pipe every frame, and one placed in an update that is never drawn is dropped.

**A baked car** lives in `src/assets`. `tools/bake.mjs` writes it and `carassets.js` reads it. Positions use a
1/16 mm grid, 1/64 mm for wheels, or the scan's own grid. A traversal in `tools/bake/meshcode.mjs` predicts
each new vertex from its neighbours. Vertices split at UV and normal seams can refer back to the same XYZ
while keeping separate shading attributes. `core/mesh.js` decodes the streams. The resulting order depends
on the traversal, so the rig finds belts, pedals and other moving parts by part number. The file also holds
the reduced index lists, a plan for the ray hierarchy (`bvh.js`), the shade on the road, and the cabin and
wiper inferred by `tools/bake/cabin.mjs`.

**The RB17** is drawn by code. Parts are authored in
`[s, w, h]` (aft, right, up). Vertex and triangle order matter to its regression hash and to code that reads a mesh
back. [RB17.md](RB17.md) has the module map. So is the **Arête GT3**; [ARETE.md](ARETE.md) has its design, its
modules and where its physics values come from.

**Drivers.** `figure.js` builds one skinned mesh in the rest pose, for the bake: a stored body for the hands and the joints, the overall
that `tools/tailor_driver.mjs` cuts and drapes offline, and gear made in code (`gear.js`, `helmet.js`). The overall has two shapes,
standing and seated; each vertex moves from one to the other by how far the joints it creases with are bent (`flex`). There are 73
joints (`skeleton.js`: a five-joint spine, moving shoulder blades, twist joints along the limbs, every finger); the helmet is one
more entry in the palette (`HELMET_SLOT`). `tools/bake/driverskin.mjs` spreads the stored body's weights over them. Three index
lists share the vertices: near (152,000 triangles), far (34,000) and distant (8,500). Each starts with the harness, left out until
the driver has buckled up. With `indirect-first-instance`, `people.js` groups up to 128 vertices and triangles
at load time. One compute group poses the shared vertices once, then filters by pixel centres. The camera projects
points relative to the eye. The sun projects world points, with clip w equal to one. Main and near-shadow views
share up to 24 MiB for indices. Each mirror can reuse that memory after the main submission. Overflow falls back
to direct drawing. See [meshoptimizer on meshlets](https://github.com/zeux/meshoptimizer#mesh-shading).

`DriverRig.pose` places every driver every frame. Only the driver's own view leaves out head and collar.
The shadow includes the helmet. On foot (`gait.js`), climbing in (`board.js`) and at the wheel (`seat.js`), code only writes a `Goal`
(`goal.js`): the pelvis, the spine's bend, the gaze, and what each hand and boot is on. `DriverRig.solve` makes the body from it: a
hand out of reach draws on shoulder blade, spine and pelvis, each within its range, in a fixed number of rounds. The climb is one
table per car of holds, in the car's frame, with the time each limb comes and goes. Keep an elbow's or knee's direction well off the
line from shoulder to wrist or hip to ankle, and that line longer than 0.2 m, or the limb flips. Marshals and pit crews are static
meshes.

The seated grip uses separate joint angles and wrist offsets per wheel. The fingers curl behind each
side grip. The thumbs go through the upper openings or lie in the RB17's thumb rests. [Hands](../src/world/people/hands.js)
stores the poses in model coordinates. Check them with the full wheel at centre and near both locks,
including release and regrip. Fitting against a circle misses the openings.

### Cockpit instruments

The displays illustrate the publicly documented functions of each instrument. Screen layouts, trigger
thresholds, rates and calibration are game settings where the team software is private. **M** or **D-pad up**
switches pages. Gear changes, shift alerts, page changes and flag transitions can trigger a redraw before the
next regular refresh. [Onboard](../src/ui/onboard.js) draws whole fields with tabular digits into a
512 × 448 texture. The 499P reuses its last signal between changes, so most updates copy only 304 rows.
[Panel coordinates](../src/world/instruments.js) in model millimetres separate the glass from the bezels.
Temporal filtering compares the coarsest mip. Rear video runs separately.

- [296 GT3](https://www.ferrari.com/en-EN/competizioni-gt/296-gt3). The lap counter counts **completed**
  laps. The race page shows estimated litres used, previous lap consumption and a moving estimate for
  the next lap. The qualifying page hides speed and fuel and shows the running clock. The brake page
  selects best lap. Side lamps identify locked wheels. See the [Bosch display](https://www.bosch-motorsport.com/products/displays/display-ddu-10/)
  and the functional description in the [296 simulation manual, pp. 7–9](https://s100.iracing.com/wp-content/uploads/2024/06/Ferrari-296-GT3-V4.pdf).
- The small left timer compares elapsed time with a lap sampled by distance. The two
  [VBOX LEDs](https://racelogic.support/motorsport/discontinued-legacy/lap-timing/vbox-laptimer-v1/ug/06-led-behaviour/)
  compare **speed** at that point. Faster is green, slower red, with a ±5 km/h range.
  Older saved laps with times alone can supply a time difference. The LEDs wait for measured speeds.
- The right display uses the [Bosch CAS-M3 EVO operating manual, sections 6 and 8](https://www.bosch-motorsport.com/media/catalog_content/downloads_catalog/pdf_catalog/operation_manual_192137739_collision_avoidance_system_cas-m_3_evo.pdf).
  [Rearview](../src/render/rearview.js) projects up to four contacts into the 78° camera at capture time.
  Range and angle gates, other cars and walls can hide targets. Closing speed determines the marker colour
  (green through 10 km/h, yellow above that, red from 20). One major division on the left gauge is 0.5 s
  of headway. The red arrows use predicted time to overlap, a different quantity. The one-second prediction
  corrects lateral drift by the mean yaw rate of the cars times their longitudinal separation. An arrow
  persists for one second after the last qualifying sample. Sudden braking can invalidate a prediction.
- [499P](https://www.ferrari.com/en-EN/hypercar/ferrari-499p). The wheel displays gear, speed, rpm, charge,
  brake balance, traction control, pressures and temperatures, lap delta and prediction. The battery bar
  follows the simulation's store. The kW field averages signed power at 30 Hz. The separate reference meter
  integrates **positive net shaft power** on every physics tick and splits work at the timing line.
  [WEC Committee D29](https://sportscar365.com/wp-content/uploads/2025/06/wec_2025_d29_hypercar_bop_03062025.pdf)
  provides the 896 MJ Le Mans 2025 reference used at every venue. It imposes no cut or refuelling rule.
- The 499P screen beside the rear camera receives local signals, including a personal blue flag and
  the driver's finish. [Race control](../src/game/signals.js) sorts posts in driving order. A slow or
  stranded car raises yellow upstream. Its projected width and the surveyed road edges determine
  whether it blocks enough of a lane for double yellow. The first safe post
  shows green. The game follows the sequence in [FIA Appendix H, section 2.5.5](https://www.fia.com/system/files/documents/appendix_h_2026_published_19102026.pdf)
  with simplified detection, timing and no steward penalties. Each post's two bits are shared by direct
  views, reflections and the cockpit. Between signals the panel is dark.

[Telemetry](../src/game/telemetry.js) uses a forecast set for temperatures and appearance when wear is off.
Pressure follows the [fixed-volume gas law](https://doi.org/10.4271/2024-01-5002). A simplified
[heat transfer model](https://doi.org/10.3390/app9245328) separates tread and cavity temperatures.
We assume a 32 s lag and a hot fill at the timing line of 1.75 bar gauge at 80 °C for slicks,
70 °C for intermediates or 55 °C for wets.
Gauge readings account for outside pressure changes with elevation.

The 296 estimates fuel flow from signed crankshaft torque and rpm. Its Willans line uses the
[US EPA ALPHA 2015 Ford 2.7 L EcoBoost V6 Tier 2 map, version 2019-11](https://www.epa.gov/vehicle-and-fuel-emissions-testing/combining-data-complete-engine-alpha-maps).
The fit scales losses for displacement and caps high-load enrichment at 20%. Racing speeds and
loads exceed the proxy map. The estimates leave mass, torque and grip unchanged.

**Mirrors.** Each face has its own off-axis frustum, padded by half a pixel for jitter. The road and terrain
use one list per view. After the main submission the terrain can reuse the node ranges of the sun cascades.
One vegetation dispatch writes separate lists for the active mirrors into the previous shadow lists.
Spray uses the same planes. The rear camera omits its own vehicle. Side mirrors can show it. Each mirror
writes separate indirect draw arguments, since all queue writes precede the command buffer. Each pass filters
bodies and wheels into the shared index pool, then draws them before the next mirror reuses that space.

The mirrors reuse the G-buffer and lighting code with a probe for diffuse bounce and the cloud panorama.
They skip screen-space occlusion and reflections, the volumetric grid, grass and individual rain streaks.
Optical mirrors update every frame. The rear cameras have their own cadence, exposure and display limits.
Keep the image and meter together on held frames. Resolve saturation at camera resolution before enlarging
the pixels on the cockpit LCD. Interpolating linear headlamp radiance first spreads clipped highlights into
neighbouring pixels. See [EMVA 1288](https://www.emva.org/standards-technology/emva-1288/) and
[MSAA in HDR](https://therealmjp.github.io/posts/msaa-overview/).

## 8. World

- **Track.** Val d'Arvenne is authored from straights and arcs. The other four load a surveyed course into the same station
  arrays plus a `SurveyRoad` with road triangles, ground pages, wall lines and pit routes.
  Nearly collinear rail runs on the same side can share a collision face across survey gaps up to
  1.1 m if the lateral step stays within 20 cm. Openings and sharp corners retain their end caps.
- **Road mesh** (`roadmesh.js`). Chunks with a near and a distant index list, and a per-station data texture for line, rubber and
  kerbs. Its shader holds asphalt, kerbs, verges, paint and wet film. The road reads the rain-occlusion map, so it
  stays damp, not soaked, under bridges. Stripes and blocks of paint are averaged over the pixel (`halfWave`), or they strobe.
- **Rubber.** `line.js` lays the line's rubber where the cars brake, corner and drive hardest (`laid`), and the road shader keeps
  it faint: about 12 % darker than the bare road at its strongest.
- **Tyre marks** (`tracks.js`) grow with the work a sliding tyre does on each metre of road (`RUBBER_WORK`).
- **Terrain** (`terraingen.js`). Baked on the GPU at load: base land, erosion, near and far heights, normals, forest mask. It is read
  back for `TerrainSampler`, which serves cameras, planting and buildings. `terrain.js` draws it as one quadtree.
  Each hydraulic batch reads a fixed bed, adds sediment in integer units and applies those changes
  before the next batch. Aligned uniform slices retain each batch seed while a single
  submission runs all the hydraulic batches. GPUs without float32 filtering interpolate
  height samples explicitly.
  The outer 420 m of a height survey blend into generated land. The forest mask uses interpolated,
  locally warped coverage and keeps its own boundary. Planting consumes a fixed number of random
  values per candidate so rejecting one tree preserves the others.
  The Alpine material bake estimates how much snow a slope can hold from its angle, the supply
  uphill and shelter from sun and sky. Its coverage and exposed rock filter together over distance.
  See [snow redistribution in mountain terrain](https://tc.copernicus.org/articles/15/743/2021/)
  and [Helbig et al. on snow cover fraction](https://tc.copernicus.org/articles/15/615/2021/).
- **Vegetation.** Plants are grown on the CPU once per environment (`ENV_TYPES`), with the sky light that reaches each leaf through
  the others baked into its vertices (`bakeLight`), and placed once per world. A compute pass sorts visible
  plants into indirect draws per view. Trees go from full mesh to a baked impostor; the reduced mesh serves far
  shadow cascades and undergrowth.
- **Grass.** The verge streams ranked roots in track chunks, nearest first. The meadow grows from a world-space
  lattice. Both use the surveyed material under each root, including mixed gravel. At load time
  `markBanks` visits just the 64 m pages indexed for tyre contacts. On the far side of the barrier,
  negative lift in `nearInfo.z` both locates the overlaid mesh and raises roots to its surface. Positive
  lift retains its original role, hiding terrain under the road. All tiers reject whole tufts against the current far-depth pyramid. High and Ultra can also use
  the idle reflection queue to [test triangle coverage](https://research.nvidia.com/sites/default/files/pubs/2011-08_High-Performance-Software-Rasterization/laine2011hpg_paper.pdf)
  before drawing. The compute shader tests pixel centres against expanded edges and opaque depth using the
  current camera jitter, wind and wheel tracks. Large triangles go straight to the rasterizer.
  The same dispatch shades each root once and caches as many blade shapes as fit. Two indirect draws
  consume the resulting lists. Bands that cannot fit even the ids draw from the same roots directly.
- **Trackside.** Builders write world-space meshes into `StaticScene.add`. Chunks can be `near`, `far` or have a `distant` index list.
  Only chunks with a masked material use a fragment shader with discard. Mark new cutouts in `CUTOUT` and keep
  those materials behind the `cutout` branch. Mixed chunks, wires in mirrors and both index ranges use the same rule.
  Beyond the close range the ray-tracing tree covers the structure, excluding fences, seats, figures and glass screens.
  Pit workers and officials share vertices between the two index ranges. [Geomorphing](https://hhoppe.com/pm.pdf)
  moves the extra vertices onto the retained edges before the switch. The velocity pass repeats the previous pose.
  `floor.js` bakes visibility from the actual boot, cabinet and tyre positions into two channels per garage.
  Red stores ambient visibility. Green attenuates static lights on the floor. The moving headlight beams
  use their own maps. The largest venue, Spa with its planned buildings, uses under 1 MiB for this data.
- **Future buildings.** What Spa and Le Mans plan to build stands apart from what they have, as `planned` in the circuit's venue.
  The setting of that name (off by default) shows it: `track.showPlanned` before the world is built, so stands, ground and
  trees follow. It takes effect when the circuit is next built.
- **Car parks** (`parkedcars.js`). `carParks` in `venuelife.js` finds the bays. Six lofted bodies share a pair of
  index lists. The shader draws windows, lamps, seams and plates from the position on the body. In the main
  view a [GPU visibility test](https://advances.realtimerendering.com/s2015/aaltonenhaar_siggraph2015_combined_final_footer_220dpi.pdf)
  keeps each car unless its entire projected bound is offscreen or behind this frame's opaque depth.
  Cars in view stream into two indirect draws. The upper paint byte keeps the wheel rotation stable across slots.
  Shadow and mirror views still draw whole lots, since each has its own visibility.
- **Crowd.** Quads per person near the camera, row cards far away, both from one atlas and the same rules for clothes.
- **New `SM` material?** Add it to `static.js` and to `venueMaterial` in `rtscene.js`, or reflections show its raw tint.

## 9. Light

- **Sun and moon** share a directional light. `main.js` uses the circuit latitude and local haze.
  [Sun and moon shadows](LIGHTING.md#sun-and-moon-shadows) explains the four cascades, their update schedule,
  precision and tile cache. The terrain contributes a local depth pass and a rolling horizon for distant mountains.
  `contactShadow` checks the thickness of the occluder. A car takes its full filter disk at once under sweeping branches.
- **Lamps** (`lights.js`). A ground grid indexes static lamps. Five axes of bit masks cull up to 32 moving lamps.
  The followed car has two projectors. Rival beams and floodlights use rounded hulls and canopies for shadows
  between cars. A [body shadow field](LIGHTING.md#reading-a-shadow-at-18-m) handles self-occlusion.
- **Diffuse light.** On every tier the standing world reads a probe volume (`ddgi.js`) at half resolution (`gi.js`): at 300 km/h a
  piece of road is on screen for a few frames, too few for rays to add up. Cars keep their place on screen, so on Medium
  and up they are traced and denoised, and the probes serve the rays' second bounce. Those rays leave the cars' lamps out: a lens is so
  small and bright that a ray in fifty met it, and it lit the wing above in red squares. `lensLight` in `ssr.js` adds up what a
  car's own lenses throw on its body, from patches kept with its ray mesh (`lampPatches` in `rtscene.js`), with one shadow
  ray; everything else has the lamps from the lamp list. Where a probe's ray meets
  the land it takes the paving and the slope there (`probeGround`). The sky a car hides from the road
  under it is baked once for each model (`carshade.js`) and moves with the car.
- **Reflections** (`ssr.js`). Rays go through last frame's lit picture first. On High and Ultra, what the screen cannot answer
  is traced against terrain, cars, venue, trees (`treeGrid` in `rtscene.js`) and far land. Low uses the environment cube.
  At resolutions divisible by eight, adapters with at least 21 sampled textures per stage
  can read the scene depth directly and build three max-depth levels in one dispatch.
  Reversed Z makes the largest value the closest surface. The general reduction folds
  odd edges into the last cell so a one-pixel occluder at the image boundary survives.
  Both probe and reflection rays use the same venue record. Three vec4s store a vertex, two edges, a
  material with tint and a pointer to an optional pair of vec4s with texture coordinates. Only signs,
  LEDs, lamps, aprons and impact barriers need this table. The 64-byte car records retain normals and livery.
  A reflection is looked up in the last frame at the place its surface had then (`lastPlace`), and lacquer has a pass of its
  own at full resolution (`lacquer`), one straight ray a pixel, with two or three frames of history.
  Until `atmosphere` clears the HDR target, that target can hold raw coat samples for the half-resolution
  ray path. The full-resolution path instead reuses its spent rough reflection texture.
  Nearby reflections intersect the car mesh first. The [panel cache](LIGHTING.md#reflected-bodywork)
  stores the fraction of indirect light that reaches a reflected panel. The paint and lamp state stay live.
  Metal flakes and bare carbon scatter over a much wider angle. Each car has a map of its environment.
  The 1,024 rays in `around` leave from the centre and ignore the car itself. The two nearest cars
  refresh every frame and the rest take turns. The map is blurred to the width of the paint lobe
  (`surroundings.js`), which the lighting pass looks up by direction alone (`flakeLight`). Never build that lobe from the
  pixels near by: it printed the car's gills and edges on the paint beside them. The environment cube, which Low and the
  mirrors' views use instead, carries the road's own strip below the horizon (`standBy` in `atmosphere.js`): without it the
  flanks mirrored the meadow around the circuit. The first mip receives the sky or garage radiance
  directly. A half-size scratch cube supplies the wider GGX lobes and the diffuse irradiance integral.
  The old 40-tap mirror kernel never moved a full texel. Removing it saves 655,360 lookups per
  refreshed face and 768 KiB of scratch space. For a 1280×720 296 garage view the mean absolute
  channel difference was 0.003 out of 255.
  Light reaches the base through lacquer of index 1.5, not from air, so its own mirror share is reduced (Filament 4.9.3; for
  pigment it is nil), and no body colour is brighter than the brightest pigment there is (`PIGMENT` in `cars.js`).
- **Material models** are the ids in `MODEL` (`common.js`). `lighting.js` reads them, and so do `gi.js` and `ssr.js`.

## 10. Weather, air, post, UI, audio

**Rain.** Each frame `rain.js` samples the part of a moving drop field inside the view.
Six size classes move with the wind and their terminal velocities. The field buffers are released
after 90 dry frames. A separate simulation of up to 16,384 drops drives splashes and road rings.
The glass simulation sweeps between the blade poses actually rendered. A new race clears the
camera water. Glass coverage and normal targets are needed only inside the cabin when droplets or
particles are present. After 90 idle frames or a circuit unload the renderer releases both targets. **Spray, smoke and dust** are GPU
particles. With a froxel grid they are lit as a volume; on Low and in mirrors they are sprites. **Airflow** is
analytic: a wake and two vortices per car, and the wake's eddies as one flow that all puffs are in (`EDDIES_WGSL`). Smoke
and dust billow in it; spray is a smooth mist, so half of the eddies' work widens its puffs instead. The grass bends in the
same air (`carGust`). The wheels' contact points are from the start of the last
step, so `game.js` moves what a car throws up on to where the car is drawn (`drawn`). How much water a tyre throws up follows
from the depth of the film it meets (`sweptFilm`) and its speed; what is too deep for the tread goes out to its sides. **Water on
the road** is what the road's shape leaves there: at load `drainage.js` sends the run-off down the surveyed cross-falls and
gradients, and `filmDepth` turns the metres that drain through a place, its fall and the rain's rate into a depth. Only where
it lies almost level does the water stand in the hollows of the surface (`swell`). The chase camera sits in its own car's spray: `chaseWater` in `common.js` thins
it along the line of sight to the body. [LIGHTING.md](LIGHTING.md) explains the water on the glass and on the bodywork.

**Post** (`Post.run`): FSR → motion blur → rain → lens and windscreen water → exposure meter → bloom →
local exposure grid → glare → film curve to the canvas. The CPU's exposure estimate sets a band; the GPU meter moves inside it.
A resolution step rebuilds scene targets and carries the previous lighting over (`carryLit`). It sets `resetHistory` for
scene-sized effects. The same camera keeps its exposure, rain, wipers, fog grid and upscaled history. Each half of
the [temporal upscaler](../src/render/fsr3.js) holds its own grid size for luminance and confidence. Sample the
previous grid once at its original size and replace it when it becomes the write target. A camera cut instead
discards the comparison and starts with no locks on thin features.

The upscaler borrows the normal buffer for dilated masks. Its luma pass reuses the reconstructed depth buffer
for new locks after reactivity has read those depths. Only the closest display pixel to an input sample takes
its lock. At native resolution the colour filter calculates this directly from the nine taps it already holds.
The history filter reduces the four rows separately. On exact row centres the outer rows have zero
weight, so only the middle two are needed to bound the result.

The blur shows a fifth of the shutter (`BLUR` in `renderer.js`), about 1/600 s: the whole of a frame wipes the road and the grass away
at racing speed and leaves a sharp car on a smear. Its taps are not dithered, or the pattern shows as a dot grid.
A car's shadow travels with the car while the road streams through it, so the blur streaks the ground only within its own
shade (`gCarShade` in `lighting.js`, the blue channel of the masks). On a car's outline it separates the car's share of a
pixel from the ground's (`outline` in `post.js`): otherwise it would throw the anti-aliasing away. The final pass bends the
view through the hot gas behind the exhausts (`heat.js`): the farther behind the gas a thing lies, the more it shifts.
Its colour is one film curve (`film` in `cameraResponse.js`) behind one fixed daylight balance, the same at every hour: what
makes noon, dusk and shade look different is the light, so correct a cast in `atmosphere.js`, not here.

**Quality.** `applyTier` hands the tier to every system. Fixed tiers have a pixel budget. Auto moves resolution first, then
tier. `setQuality` in `renderer.js` is the place to see what a tier means for light.

**UI.** `createUI` builds the whole page once; screens are sections that fade. A menu page is data and `createMenu` draws it. The UI
never changes the game: it calls `handlers.onX` in `main.js`. A setting is a row in `SETTINGS_SCHEMA`.
The garage and the track selector are one screen (`browse.js`) with two pages; its top says what a page has to offer. Cars and circuits
are read from their lists, so a new one appears by itself; after a change to a circuit's track run `tools/outlines.mjs`.
Type, colours and margins are set once (`:root` in `index.html`, the voices at the top of `styles.js`), and everything is sized in
rem, which follows the screen. The HUD compares with the last value before it writes, never reads a size back in the frame, and has
three rates. Gear, traction control and ABS update every frame. Pedal samples and speed use 50 ms slots
so the trace covers five seconds at different display rates. The tower updates every 200 ms.
The map reads positions from the same standings. The full circuit caches the road and splits until the
track or canvas size changes. The zoomed map follows the interpolated road tangent, while the arrow
tracks the car's own heading. Names from players are written with `textContent` only.

**Vibration** (`game/vibration.js`) sends a gamepad's two motors a new strength twenty times a second, from the wheels' slip, the kerbs,
the ABS, gear changes, knocks and the floor touching the road, and stops them in menus and pauses.

**Audio.** `packParams` turns a frame into a parameter vector (`paramLayout`), posted to an AudioWorklet. The worklet gets the source text of
`createKernel`, so that function may use nothing from outside but `paramLayout` and `defaultParams`. Up to ten rivals have a voice.
Each car's engine has an entry in `ENGINES` (firing order, pipes, gas flow, turbine, gear teeth); `voiceOf` picks it. Loud and quiet follow from the pulses: the jet noise and the gears are measured by them.
Traction control retards the spark first, then leaves out cylinders evenly, up to three in ten, and closes the throttles for the rest. Do not leave them out at random or with bangs: that crackles. Do not only weaken the charges or cut without the retard's added roar either: the sound between the pulses drops out and the engine turns thin (`test/audio.test.mjs` checks both).
Echoes come from `surroundings(track)`, made from the venue's plan: the distance and hardness of the stands, buildings and bridges by lap position. The barriers' come from the track, the trees' from the terrain sampler; `HALL` is the studio. The open air has almost no reverberation, and should not get a constant one.
The floor on the road is heard from its contact in `vehicle.js`: a `bottom` event with a `hit` (m/s) is an end of the floor coming down, one knock; `floorPower` (W) is the rubbing while it stays, a scrape. The events without a `hit`, every 0.05 s of one contact, are for the sparks: played as knocks they crackle. `OpeningRevs` carries the film's revs into the race.
On a wet road tyres squeal little, and scrub and locked wheels are quieter.

## 11. Looks removable, but is not

The hash is the commit that introduced or last explained the rule (`git show <hash>`).

| What | Why it stays | Commit |
| --- | --- | --- |
| **Build and tests** | | |
| Printable ASCII payloads (originally base 85, now 91 symbols) | Hosts could not review a page with control characters | `5a050fa` |
| Assets not deflated by the build | They are compressed already | `269f085` |
| Sorting the 499P's vertices when its scan is read (`flags & 8`) | The file order packs smaller; detail meshes and the wiper fit need the old numbering | `ffb7d75` |
| Caches in `device.js` keyed by device | Tests swap `gpu.device` for mocks | `d728ee6` |
| **Frame and device** | | |
| Group tree culls in `Renderer.cull`, then group grass after opaque depth | Sharing each stage limits pass overhead. Delaying the blades means the current cars, fences and terrain can hide entire tufts | |
| Keep grass before `SSR.run` | The blade lists borrow separate aligned slices of the reflection queue. SSR clears its header after both draws. Rebind the slices after resize | |
| Two fullscreen passes, `lighting` and `atmosphere` | One would need more than 16 sampled textures | `c353b52` |
| `link`, `entryBindGroup` | One shader module feeds several automatic layouts | `e63c68d` |
| `_splitEncoder` before the mirrors | Mirror culls write buffers that the main view's commands still use | `5dd769b` |
| Cars' GPU objects made after the world | Else the first circuit switch destroys them | `11f212e` |
| `lit` kept beside `hdr`, and `carryLit` | Reflections need last frame's light without haze, also after a resolution step | `a5ba7e9` |
| `_rayBudget` | Caps Ultra's rays above about 1440p | `d728ee6` |
| Late frame start and the cap of two frames | Input latency; the timings are in the comments | `5dd769b` |
| Probe reset on a jump of the sun (`_previousSunSin`) | Else daylight stays in the probes at night | `4889c6b` |
| Three depth pyramids | They reduce differently: median, nearest, farthest | |
| **Light and sky** | | |
| `coatLobe` beside `D_GGX` | The guard against zero in `D_GGX` outweighs the peak of a lobe as narrow as lacquer's | |
| `carProfile.js` beside real shadow maps | Only car shadow for floodlights, rival beams and distant sun; also blocks rain | `4889c6b` |
| First cascade without tree crowns, plus its `lift` | Saves most of its cost beside forests; the second cascade supplies the crowns | `e63c68d` |
| `tallPenumbra` compares both cascades texel by texel | The first does hold the branches; judged by mean distance, tree shade broke into dots | |
| Tile restore of cached cascades (`restorePipe`) | Much cheaper than copying whole layers | `5dd769b` |
| Screen-only reflection entry point | Medium omits world misses. High and Ultra batch them in [rows](LIGHTING.md#wet-roads-and-reflections). | |
| `exitWithin` for car rays | The reduced mesh lies off the drawn one | `29617b0` |
| Probe staging textures and copies | The update samples the atlas it writes | `4889c6b` |
| `WGSL_DDGI_FAST` | Cheap single-probe lookup for Ultra's second bounce | `b568e55` |
| Sky-only probe seed (`needSeed`) | The cloud panorama reads the irradiance cube before it is rebuilt | `b568e55` |
| CPU copy of the sky's transmittance | Sun colour and exposure are needed before the GPU answers | `e63c68d` |
| Probe and reflection shading that look like copies of `lighting.js` | Deliberately cheaper versions for secondary hits | |
| **Water, particles, post, mirrors** | | |
| `rain-native` beside `rain-post` | Hardware depth rejection at full resolution | `4889c6b` |
| `waterAt` and `lineFilm` (JS) beside `dryLine` (WGSL) | Grip, spray and picture must have the dry line in one place | |
| `sweptFilm` (JS) beside `filmDepth` (WGSL) | Tyre emitters and road shader need the same law on both sides | `4889c6b` |
| Particle velocity `writeMask: 0` | Spray must not overwrite the motion of what is behind it | `5dd769b` |
| Splash slots apart from the emitted ones | GPU-born splashes must not race the CPU's ring | `8b21cc9` |
| Both `outsideCabin` and the glass mask | One covers the interior, the other glass pixels | `b568e55` |
| `TIP_SLOTS` reserved on the windscreen | A full pool would swallow the water that leaves the blade | `4889c6b` |
| Two wiper mechanisms, `findWiper` and `wiperWgsl` | One is fitted to an imported mesh, the other is authored | `5dd769b` |
| `KNEE` path around the upscaler | Keeps very bright lights out of the tone-mapped history | `5dd769b` |
| Optical mirrors drawn every frame | Alternate frames gave a double image at speed | `d728ee6` |
| One tree list across mirrors | Append each plant once on the first frustum it touches | `5dd769b` |
| **World** | | |
| `cover()` (JS) and `groundField()` (WGSL) decode the same pages | Tyres and pixels must agree | `65ae0a6` |
| `locate` inverts the turning frame | Projection on chords paused lap progress in bends | `65ae0a6` |
| `surveyLodRows` checks | Each prevents a visible seam; tests cover them | `78172a1` |
| `foldData` | Laps longer than the texture limit | `c87dcd9` |
| `terrainFootprint` on the CPU | Needs a conservative raster, which the GPU is not | `c87dcd9` |
| `nearWeight` in JS and WGSL | Sampler and shader must blend alike | `c87dcd9` |
| Integer sums in the erosion | Order-independent writes | `c87dcd9` |
| `clipToFold`, `foldedStations`, `wallFrame` | Offset lines fold inside tight corners | `bc0c299` |
| `seatedProfiles` | Feet for surveyed barriers above sloping ground | `aad6543` |
| `gradeLitEnds` | Steps floodlight down at the ends of the lit straight | `5dd769b` |
| Second random stream for a wood's mantle | Keeps that layer from moving the woods | `4889c6b` |
| `alphaCut` instead of alpha to coverage on leaves | Sprays of small leaves vanish or clot at a distance without a threshold that varies; coverage and a sample mask cannot be combined | |
| Random sample mask per card in `fs_bake` | Else overlapping sprays share the same samples and distant crowns turn to lace | |
| Two frames per building part, `at(a)` beside `F` | Fronts such as Spa's lower boxes follow a wall that bends and climbs | |
| `CROWN_DEPTH` pass | Lets impostor hulls keep early depth rejection | `4889c6b` |
| **Cars and drivers** | | |
| Different eye offsets per class | Each fits its cabin; not drift | `1fa3dab` |
| `ARRIVAL`, `strideLength` in a people file, used by the race | One rule, so feet do not slide | `1fa3dab` |
| No backface culling on car bodies | Thin wings and cabins are seen from both sides | |
| RB17: two tessellators, `emitSurface` and `surfaceMesh` | Merging them changes the shape | `e25a2dd` |
| RB17: no welding, split normals | They are authored | `0a8e296` |
| RB17: `CarMesh.uv`, never output | Parts read it back while building | `e25a2dd` |
| RB17: several loft and difference helpers that look alike | They differ in vertex order or last bits; merging was tried and moves normals | `e25a2dd` |
| RB17: the driver's seat has belts, and so has the figure | The car's lie on the empty seat and go when the driver sits down (`cabinMotion.js`) | |
| Two shapes of the overall, not one bent by the bones | Cloth cut to stand cannot sit without tearing or ballooning | |
| **Simulation, network, UI** | | |
| `TYRE_FORCE_MAX`, `BODY_RATE_MAX`, `_sound` | Contain a car whose numbers blow up | `fe8aa0b` |
| `muDriveRatio` | Launch grip, tuned apart from cornering | `18f0303` |
| Two tyre temperatures, in `game.js` and `compound.js` | Smoke reacts in milliseconds, grip over laps | `85ec516` |
| `formation.js` uses a kinematic path before a standing start | Every car ends exactly in its box | `e63c68d` |
| `validRecord` after a clamped decode | Second guard for the server | `fe8aa0b` |
| Prediction, no interpolation delay | Measured choice; contact needs cars where they are | `06df8bb` |
| `navGuard` | Keys held at the flag must not press "Race again" | `fe8aa0b` |
| `saved` and `settings` in `ui.js` | A lobby must not overwrite the player's choices | `adb0bc2` |
| Asset bytes kept in `surveyedroad.js` (`packed`) | A page can read each asset only once | |
| All hints of a menu page stacked in one cell | Rows must not move under the pointer | `4889c6b` |

**Suspected bugs that were tested and are fine**

- *Headlamp bounce is counted twice on Ultra.* True, but too small to see: the road ahead measures 1.0025 times High.
- *The morning fog's floor is never set.* Zero is near the lowest ground on the surveys, except at the Nürburgring, where no fog reaches the track.
- *The particle draw list can overflow.* The worst sampled frame used 26,269 of 32,768 entries. A standing start inside the pack was not sampled.
- *A car sliding along a wall is slowed once per segment.* Measured 1.0 to 1.2 contacts per step.
- *Reduced car meshes have faces wound against their normals.* True. Refusing those collapses made the far meshes look worse.
- *Mask edges of surveyed forests need a blend at the border.* A blend drew a new line of trees there.

**Tried and dropped**

- An adaptive bit coder for the assets: 3 % larger than deflate.
- Coarser heights, aprons or car vertices: each step visibly moved trees, ground or reflections.

## 12. Known limits and open ends

- Erosion can vary between GPU implementations because the downhill path uses floating point.
- Distant survey forest boundaries can still show the source grid from above.
- The reduced car meshes approximate fine paint boundaries, openings and moving parts.
  World rays follow active wing hinges, but doors, wipers and suspension still use simplified geometry.
- HDR uses extended sRGB values on a float canvas. Actual peak luminance still needs a physical HDR display check.
- Auto's rule for a display that slows down is tested in Node, not on a real 120 Hz screen.
- The audio kernel's speed is measured in Chrome only.
- Server limits are per connection, so one machine can take every seat.
- A browser that dies keeps its place until a ping fails.
- A page on the host's own computer can become the host player. [MULTIPLAYER.md](MULTIPLAYER.md) lists the other trust limits.
- The scripts that made the terrain and forest files are only in git ([tools](../tools/README.md)).
- A bank must rise more than 0.2 m across the 0.3 m probe (`BANK_STEP` and `BANK_PROBE`). Shallower steps can launch the car.
- Rivals can still run wide on fast exits or wait behind a stranded car in close traffic.
- A streak of rain can miss its splash on the road: each quarter-metre cell keeps only the strongest.
- Only the followed car has two headlight shadow maps. The other cars have one beam and rough blockers. Spray in a reflection is lit as from the main view.
