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
npm run build                                # stale models -> src/assets/, src/ -> Alpenglow.html
npm run check                                # fails if a model's asset or Alpenglow.html is out of date
node tools/bake.mjs                          # the first half of the build: cars and driver (up to 2 minutes)
npm test                                     # node --test: races in Node, GPU classes on mock devices, no browser
node tools/build.mjs --split <dir>           # split build
npm run serve                                # race server on http://localhost:8642
```

- **Bundle.** Each module becomes a function in a registry. Runs of modules are deflated into blocks by reader: `shared`
  (page, server) and `client` (page). Blocks and assets are
  printable base-85 text. The assets are compressed already, so the build does not deflate them again.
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

No Node test runs `main.js`, `input.js` or `trees.js`, and none compiles WGSL. After a change to a shader or to the
main loop, run the game.

## 2. Map of `src/`

| Path | What it holds |
| --- | --- |
| `main.js` | Boot, worlds, the frame loop, weather to sky, the audio feed, game flow |
| `devhooks.js`, `index.html` | Localhost hooks; the page shell, CSS variables and pre-boot screen |
| `core/` | Maths, base-85 and inflate, assets, storage (`store.js`), sun path (`sun.js`), long work in pieces (`pieces.js`), the reader of baked meshes (`mesh.js`) |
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
| `render/` water, particles | `world/track/drainage.js`, `rain.js`, `rainPhysics.js`, `windscreen.js`, `particles.js`, `tracks.js` |
| `render/` objects | `cars.js`, `carsurface.js`, `carlivery.js`, `heattint.js`, `tyremarks.js`, `tyreshape.js` (a loaded tyre), `carlod.js`, `coverage.js`, `cabinMotion.js`, `people.js`, `static.js`, `crowdatlas.js`, `mirrors.js`, `textures.js`, `materials.js`, `fardepth.js`, `studioroom.js` |
| `render/` display | `post.js`, `fsr3.js`, `heat.js`, `localexposure.js`, `cameraResponse.js`, `paused.js` |

## 3. One frame

`loop` in `main.js` runs on every display tick and decides whether to start a frame. At most two frames are in flight
(`app.maxInflight`). If the GPU is still busy, the next frame starts about 4 ms before the GPU should be free, so the
controls are read late. A frame started in a tick steps to the display's own time for it, not to the moment the callback ran
(`tick`); a late frame and a network race use `performance.now()`. `startFrame` then runs:

1. `flowTick` (`menuTick` with no race): polls input, drives menus and prompts, turns race events into messages and sounds, opens the results.
2. `PausedFrames.reuse`: behind the pause menu, drawing stops once the picture has settled.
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
| Wheel marks and water film | `tracks.js` | Water only on wet frames |
| `prepare` on each drawable | drawables | Culling, detail levels, uploads, compute culls |
| Sun or moon cascades | `shadows.js`, `renderer.js` | Skipped with no direct light |
| Headlamp depth maps | `headlights.js` | The followed car's lamps only |
| Mirror plan | `mirrors.js` | Before the particles, which light what the mirrors see |
| Particles, splash simulation, spray grid | `particles.js`, `rain.js` | `onBeforeVolume` hook |
| Froxel light | `volumetrics.js` | Medium and up |
| `gbuffer` | drawables | Road, scene, trees, grass, terrain, cars, people |
| Crown depth, far-depth pyramid | `trees.js`, `fardepth.js` | Next frame's vegetation occlusion |
| Headlamp bounce grid, glass prepass | `headlights.js`, `windscreen.js` | |
| Mirror views | `mirrors.js` | After the first encoder is submitted |
| Ambient occlusion, clouds | `ssao.js`, `clouds.js` | Low takes its clouds from the panorama |
| Reflections, then traced diffuse light | `ssr.js` | Reflections Medium and up, diffuse rays Ultra only |
| Probe update, diffuse light at half resolution | `ddgi.js`, `gi.js` | |
| `lighting`, then `atmosphere` | `lighting.js` | Lit surfaces; then sky, lake, haze, clouds, froxels |
| Rain field | `rain.js` | `onBeforeTransparent` hook |
| `transparent` | hooks in `main.js` | Mirror glass, fences, glazing, lightning, particles |
| Post chain | `post.js` | See section 10 |

**Drawables.** The renderer knows them only by what they implement: `prepare`, `draw(pass, kind, viewIndex, view)`, and
optionally `cullView`, `drawLamp`, `finishDepth`, `skipMirror`, `dynamicShadow`, `rainCaster`.

**G-buffer.** Albedo (sRGB), octahedral normal with roughness and metallic, material (model id, parameter, occlusion,
emissive), velocity. A surface's own light takes the colour of its albedo, so a hot brake disc
sets both (`glowing` in `cars.js`). Depth is reversed: 0 is the sky. HDR targets and the froxel grid hold pre-exposed radiance (`froxelLight` reads the grid in nits).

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

**To the grid** (`goRacing`). The car leaves through the garage door while the circuit is built, and the race's card (`raceCard`)
stands there to be read meanwhile. The film covers the work and does not add to it: `DriveOut` lights a panel for each part done,
and the shutter and the car start as soon as what is left, at the pace so far, fits into the way out. `progress` in `buildWorld`
therefore gives shares of the time, as measured. The picture goes white, `startRace` cuts to the grid and `OpeningShot` leads to
the driving view, with the instruments on after a second. A time trial and qualifying show a card with the times to beat over that
shot, as those are only known by then; the run waits for it. A restart opens in the driver's own view at once. Film and shot can
be skipped. With reduced motion there is a loading screen in their place.

**Room for the pictures** (`core/pieces.js`). The long steps of a build are jobs, generators that yield every millisecond or so,
and `inPieces` lets the browser draw after each `pace.piece` of work: 5 ms while a film runs or the title is up, no limit where
nothing moves. A new step that takes longer than a few milliseconds should be one too. What the next race needs in any case is
made the same way while the title stands still (`readAhead`): the way out of the garage, the trees as they grow, and the survey of
the circuit selected, which is let go again if another is raced on.

**From scene to scene.** The film out of the garage is the only transition with a length of its own, and it covers the loading. A new
race without it and the way back to the title are covered in the dark (`ui.cover`) until the first pictures stand (`uncover`). A
restart, a put-back and the change to the driver's own view cut. `app.flash` lets the light the car drives out into fall again.

`buildWorld(id)` makes everything that belongs to a circuit: survey data, `Track`, map, terrain, road, trackside and its ray
tracing tree, lamps, signs, trees, grass. While it runs, `gpu.scope` is an array that records every new buffer and
texture; `disposeWorld` destroys that list. So anything created during a build that must outlive the world has to go
through `unscoped()`.

`installWorld` orders the drawables and makes a new `Game`. `switchCircuit` keeps only the latest request. The renderer, cars, people, particles, rain, input, audio and
UI live for the whole page. `boot` starts them side by side: none may wait for another in its `init`. The world's own parts
wait only for what they read (`together`).

## 5. Simulation and race

- **Clock.** `Race.step` runs fixed steps at 360 Hz (`SIM_HZ`). Rivals and tyres run every fourth step.
  Drawing blends the last two steps with `race.alpha`. The page, the server and the tools call the same code.
- **Roles.** `solo` runs all; `host` runs rivals, rules and timing; `client` simulates its own car only.
- **One car step** (`Car.step`): driver aids and gearbox, wheel contacts, suspension, tyre forces, powertrain and
  brakes, aerodynamics, floor contact, integration, lap position. `collideWalls` follows, then car-to-car contact once for
  the field.
- **Aids and tyre.** The steering limit and stability control take their grip from `_latGrip`, which follows the fitted set (`car.tyres.k`) and the water
  under the wheels (`wetK`).
- **Tyre lag.** The lateral relaxation length shortens as the tyre slides, so a slide answers the wheel sooner.
- **Sliding grip.** Past its peak a tyre holds less the faster it slides over the road, down to about 0.72 of the peak for a locked
  wheel at speed (`SLIDE_LOSS` in `tire.js`).
- **Grip in the wet.** Each wheel has the water of its own place on the road (`waterAt` in `weather.js`): the dry line grips, painted
  kerbs are slippery, and in standing water a tyre aquaplanes from a speed that its tread sets (`wetRoadGrip`).
- **Car against car.** Two boxes in plan with round corners (`CORNER_R`), so a corner glances off a corner. The rebound shrinks
  as the closing speed grows (`rebound`), and friction stops the sliding at most, so contact never adds energy. Walls follow the
  same law (`wallRebound`); a tyre wall gives back less.
- **Ground.** Physics asks `Track.surface` and `Track.vehiclePosition`, never the terrain sampler. Surveyed circuits answer from
  triangles; Val d'Arvenne answers with formulas per station, which must match its road mesh (the ends of kerb runs, gravel
  beds).
- **Walls.** Surveyed circuits test the car's box against wall segments, and its corners against steep ground. Val d'Arvenne
  tests four corners against the wall offset at each station.
- **Phases.** `formation`, `grid`, `racing`, `finished`. Starts: `standing`, `rolling`, `formation`, `lemans`.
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

**Models.** The Ferrari SF-26, 499P and 296 GT3 are scans (of the 296 the shape only, its paint is `LIVERIES` in `carlivery.js`), the RB17 and the Arête GT3
are drawn by code; all are baked. The comment at the top of `carslot.js` is the contract. Each vertex carries a material zone (`ZONE`) and
a rig part. `Cars` generates one shader module per model, because each rig has its own vertex code.

**Detail.** The bake (`tools/bake/lods.mjs`) makes a medium mesh of 45,000 triangles and a far one of 12,000. Bodies over 500,000
triangles also get a pack mesh. `carlod.js` picks among them, and changes cross-fade by dither. `coverage.js` drops triangles
of dense meshes that touch no pixel centre; it needs
`indirect-first-instance`. Mirrors and lamp depth maps choose detail by their own picture size.

**Liveries** (`carlivery.js`). A model either has a paint map or gets its colours from regions laid out in metres. Numbers and
sponsor names (all invented) are laid over both from one sheet; `setNumber` gives each car its own. Keep real marks out.
Bare carbon is a dark grey metal under a thin clear skin, as graphite is, with its weave only within reach of it; what a part of a scan
is made of is read back from the colour in its picture (`carsurface.js`).
The exhausts take their straw and bronze from the thickness of the oxide on a hot nickel-chromium alloy (`heattint.js`), a table
worked out from measured optical constants. A model's `anchors.exhausts` must lie on the lips of its pipes.
A pop's flame is a volume of glowing soot torn by noise that rides with the gas, followed along each pixel's ray (`particles.js`,
kind 8). `Game._flame` places it anew at the pipe every frame, and one placed in an update that is never drawn is dropped.

**A baked car** (`tools/bake.mjs`, read by `carassets.js`) holds its meshes on a grid of 1/16 mm (wheels 1/64 mm, a scan its own), as
a walk over the surface (`core/mesh.js`; `tools/bake/meshcode.mjs` writes it): one byte says how the next triangle joins, and each
number of a vertex is its difference from what the neighbours foretell. Vertices and triangles come out in another order than the
generator's, so nothing after the bake may count on it: moving parts, belts and pedals are known by part number. With the
meshes come their levels, the plan of the traced-ray tree (`bvh.js`: only where each node is cut, the tree is built by it at load),
the shade on the road, and the cabin and wiper read off the glass (`tools/bake/cabin.mjs`).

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
the driver has buckled up.

`DriverRig.pose` places every driver of all three cars each frame, and each camera sees the same figure; the driver's own view
leaves out head and collar. On foot (`gait.js`), climbing in (`board.js`) and at the wheel (`seat.js`), code only writes a `Goal`
(`goal.js`): the pelvis, the spine's bend, the gaze, and what each hand and boot is on. `DriverRig.solve` makes the body from it: a
hand out of reach draws on shoulder blade, spine and pelvis, each within its range, in a fixed number of rounds. The climb is one
table per car of holds, in the car's frame, with the time each limb comes and goes. Keep an elbow's or knee's direction well off the
line from shoulder to wrist or hip to ankle, and that line longer than 0.2 m, or the limb flips. Marshals and pit crews are static
meshes.

**Mirrors** draw the scene again from each visible mirror, through the same G-buffer and lighting, without ambient occlusion,
screen reflections, froxels or grass. Falling rain is not drawn in them.

## 8. World

- **Track.** Val d'Arvenne is authored from straights and arcs. The other four load a surveyed course into the same station
  arrays plus a `SurveyRoad`: road triangles, ground pages, wall lines and pit routes.
- **Road mesh** (`roadmesh.js`). Chunks with a near and a distant index list, and a per-station data texture for line, rubber and
  kerbs. Its shader holds asphalt, kerbs, verges, paint and wet film. The road reads the rain-occlusion map, so it
  stays damp, not soaked, under bridges. Stripes and blocks of paint are averaged over the pixel (`halfWave`), or they strobe.
- **Rubber.** `line.js` lays the line's rubber where the cars brake, corner and drive hardest (`laid`), and the road shader keeps
  it faint: about 12 % darker than the bare road at its strongest.
- **Tyre marks** (`tracks.js`) grow with the work a sliding tyre does on each metre of road (`RUBBER_WORK`).
- **Terrain** (`terraingen.js`). Baked on the GPU at load: base land, erosion, near and far heights, normals, forest mask. It is read
  back for `TerrainSampler`, which serves cameras, planting and buildings. `terrain.js` draws it as one quadtree.
- **Vegetation.** Plants are grown on the CPU once per environment (`ENV_TYPES`), with the sky light that reaches each leaf through
  the others baked into its vertices (`bakeLight`), and placed once per world. A compute pass sorts visible
  plants into indirect draws per view. Trees go from full mesh to a baked impostor; the reduced mesh serves far
  shadow cascades and undergrowth. Grass streams in chunks near the camera, the nearest first; Low has none.
- **Trackside.** Builders write world-space meshes into `StaticScene.add`. Chunks can be `near`, `far` or have a `distant` index list.
  Chunks that are not `near` also enter the ray-tracing tree, which leaves out fences, seats, figures and glass screens.
- **Future buildings.** What Spa and Le Mans plan to build stands apart from what they have, as `planned` in the circuit's venue.
  The setting of that name (off by default) shows it: `track.showPlanned` before the world is built, so stands, ground and
  trees follow. It takes effect when the circuit is next built.
- **Car parks** (`parkedcars.js`). `carParks` in `venuelife.js` finds the bays. The cars are instances of six lofted bodies that share one
  index list; windows, lamps, seams and plates are drawn in the shader from the place on the body.
- **Crowd.** Quads per person near the camera, row cards far away, both from one atlas and the same rules for clothes.
- **New `SM` material?** Add it to `static.js` and to `venueMaterial` in `rtscene.js`, or reflections show its raw tint.

## 9. Light

- **Sun and moon** share one directional light; the moon takes over after twilight. The clock's sun stands as at the circuit's
  latitude, and the haze is the circuit's own: both are in the climate table in `main.js` (`climateOf`, `setAir`). Four cascades. The first is drawn every
  frame. The others keep a cache of static casters and draw moving ones on top; one cache a frame is drawn again, the one most overdue.
  `contactShadow` adds short shadows from the depth buffer; a hit counts only if the thing in front is wide enough to be as thick
  as the test assumes, so rods and stays keep just their real shadow.
  The surfaces of cars take the full filter disk at once (`gShadowSwept`): tree shade sweeps over them too fast to average.
- **Lamps** (`lights.js`). Static lamps sit in a ground grid. Up to 32 dynamic lamps are culled by bit masks along five axes
  (`dynamicMask`). The followed car's headlamps are projectors with depth maps; other cars get one beam each. Lamps without
  a depth map are shadowed by cars only, through simple car shapes (`carProfile.js`).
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
  A reflection is looked up in the last frame at the place its surface had then (`lastPlace`), and lacquer has a pass of its
  own at full resolution (`lacquer`), one straight ray a pixel, with two or three frames of history.
  The cars' reduced meshes are asked first what a car hides from its own lacquer; the picture only supplies what stands
  around it. The metal flakes under the lacquer, and the fibres of bare carbon, scatter wide, and what they mirror belongs to the place, not to the panel:
  1024 rays leave the car through its own body (`around` in `ssr.js`; each frame for the two nearest cars, in turn for the
  others) and are blurred to the lobe of the paint
  (`surroundings.js`), which the lighting pass looks up by direction alone (`flakeLight`). Never build that lobe from the
  pixels near by: it printed the car's gills and edges on the paint beside them. The environment cube, which Low and the
  mirrors' views use instead, carries the road's own strip below the horizon (`standBy` in `atmosphere.js`): without it the
  flanks mirrored the meadow around the circuit.
  Light reaches the base through lacquer of index 1.5, not from air, so its own mirror share is reduced (Filament 4.9.3; for
  pigment it is nil), and no body colour is brighter than the brightest pigment there is (`PIGMENT` in `cars.js`).
- **Material models** are the ids in `MODEL` (`common.js`). `lighting.js` reads them, and so do `gi.js` and `ssr.js`.

## 10. Weather, air, post, UI, audio

**Rain.** The falling rain is not simulated: each frame `rain.js` generates the drops in view from a hashed field that moves with
wind and fall speed. A separate set of 16,384 drops makes splashes and road rings. **Spray, smoke and dust** are GPU
particles. With a froxel grid they are lit as a volume; on Low and in mirrors they are sprites. **Airflow** is
analytic: a wake and two vortices per car, and the wake's eddies as one flow that all puffs are in (`EDDIES_WGSL`). Smoke
and dust billow in it; spray is a smooth mist, so half of the eddies' work widens its puffs instead. The grass bends in the
same air (`carGust`). The wheels' contact points are from the start of the last
step, so `game.js` moves what a car throws up on to where the car is drawn (`drawn`). How much water a tyre throws up follows
from the depth of the film it meets (`sweptFilm`) and its speed; what is too deep for the tread goes out to its sides. **Water on
the road** is what the road's shape leaves there: at load `drainage.js` sends the run-off down the surveyed cross-falls and
gradients, and `filmDepth` turns the metres that drain through a place, its fall and the rain's rate into a depth. Only where
it lies almost level does the water stand in the hollows of the surface (`swell`). The chase camera sits in its own car's spray: `chaseWater` in `common.js` thins
it along the line of sight to the body. [LIGHTING.md](LIGHTING.md) explains the water on the glass.

**Post** (`Post.run`): FSR → motion blur → rain → lens and windscreen water → exposure meter → bloom →
local exposure grid → glare → film curve to the canvas. The CPU's exposure estimate sets a band; the GPU meter moves inside it.
A resolution step rebuilds the scene targets and carries last frame's lit picture over (`carryLit`). It sets `resetHistory` but
is not a cut: what is held in the world or at display size (exposure, rain, wipers) resets on `view.misc2.z`, which stays 0.
The blur shows a fifth of the shutter (`BLUR` in `renderer.js`), about 1/600 s: the whole of a frame wipes the road and the grass away
at racing speed and leaves a sharp car on a smear. Its taps are not dithered, or the pattern shows as a dot grid.
A car's shadow travels with the car while the road streams through it, so the blur streaks the ground only within its own
shade (`gCarShade` in `lighting.js`, the blue channel of the masks). On a car's outline it separates the car's share of a
pixel from the ground's (`outline` in `post.js`): otherwise it would throw the anti-aliasing away. The final pass bends the
view through the hot gas behind the exhausts (`heat.js`): the farther behind the gas a thing lies, the more it shifts.
Its colour is one film curve (`film` in `cameraResponse.js`) behind one fixed daylight balance, the same at every hour: what
makes noon, dusk and shade look different is the light, so correct a cast in `atmosphere.js`, not here.

**Quality.** `applyTier` hands the tier to every system. Fixed tiers have a pixel budget. Auto moves resolution first, then
tier. `setLightQuality` in `renderer.js` is the place to see what a tier means for light.

**UI.** `createUI` builds the whole page once; screens are sections that fade. A menu page is data and `createMenu` draws it. The UI
never changes the game: it calls `handlers.onX` in `main.js`. A setting is a row in `SETTINGS_SCHEMA`.
The garage and the track selector are one screen (`browse.js`) with two pages; its top says what a page has to offer. Cars and circuits
are read from their lists, so a new one appears by itself; after a change to a circuit's track run `tools/outlines.mjs`.
Type, colours and margins are set once (`:root` in `index.html`, the voices at the top of `styles.js`), and everything is sized in
rem, which follows the screen. The HUD compares with the last value before it writes, never reads a size back in the frame, and has
three rates: every frame, 48 ms for figures that count, 200 ms for figures that are read. The lamps for traction control and ABS are
watched every frame and stay lit a moment, because the aids cut in for less than a tick. Names from players are written
with `textContent` only.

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
| Base-85 text, not a denser code | Hosts could not review a page with control characters | `5a050fa` |
| Assets not deflated by the build | They are compressed already | `269f085` |
| Sorting the 499P's vertices when its scan is read (`flags & 8`) | The file order packs smaller; detail meshes and the wiper fit need the old numbering | `ffb7d75` |
| Caches in `device.js` keyed by device | Tests swap `gpu.device` for mocks | `d728ee6` |
| **Frame and device** | | |
| One compute pass for all plant culling (`Renderer.cull`) | A second pass beside it costs about 0.7 ms | |
| Two fullscreen passes, `lighting` and `atmosphere` | One would need more than 16 sampled textures | `c353b52` |
| `usedBindings`, `entryBindGroup` | One shader module feeds several automatic layouts | `e63c68d` |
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
| Scissored restore of cached cascades (`restorePipe`) | Much cheaper than copying whole layers | `5dd769b` |
| Inline ray path beside the ray queue | Medium, and devices without room for the queue | |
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
| Mirrors drawn every frame | Alternate frames gave a double image at speed | `d728ee6` |
| One union view for trees and terrain in mirrors | They keep one list per frame | `5dd769b` |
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
| No culling on car bodies | Thin wings and cabins are seen from both sides | |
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
| `_standingFormation` moves cars on rails | Every car ends exactly in its box | `e63c68d` |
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

- Copying the sky into the first level of the filtered probe instead of filtering it: the picture changes.
- An adaptive bit coder for the assets: 3 % larger than deflate.
- Coarser heights, aprons or car vertices: each step visibly moved trees, ground or reflections.

## 12. Known limits and open ends

- Val d'Arvenne does not load identically each time: erosion reads and writes race on the GPU, and planting uses one random stream.
  A few trees and the far mountains differ. Any change to the forest mask moves nearly every tree.
- Surveyed ground steps where it meets the generated land, by up to 122 m, at least 592 m from the track where measured.
- Forest edges on surveyed circuits show the mask's stair steps from about 300 m up.
- Three trees at Spa stand among the parts of a footbridge.
- At about 30 m the RB17's paint shows dark specks of carbon (3.6 % of its paint pixels in the medium mesh).
- The drawn blade and the glass water take the wiper's period from rain values about 5 % apart.
- The terrain casts no shadow into the cascades; far mountains shade through the horizon map.
- Rain buffers are sized for the tier's worst case and stay allocated after the rain.
- `float32-filterable` is requested but its absence is not handled; some phones lack it.
- HDR output uses the same 2.2 encoding as SDR. This is unchecked on an HDR display.
- Auto's rule for a display that slows down is tested in Node, not on a real 120 Hz screen.
- The audio kernel's speed is measured in Chrome only.
- A free rail end 0.08 to 1 m from the next run can still catch a car. It is in the barrier data.
- Server limits are per connection, so one machine can take every seat.
- A browser that dies keeps its place until a ping fails.
- A page on the host's own computer can become the host player. [MULTIPLAYER.md](MULTIPLAYER.md) lists the other trust limits.
- The scripts that made the terrain and forest files are only in git ([tools](../tools/README.md)).
- Ground that rises less than 0.4 m within 0.6 m is no bank (`BANK_STEP`): a car that crosses such a step at speed flies.
- An F1 rival runs up to 1.7 m wide of its line at Spa's fast exits, 2.3 m on the Nordschleife. A car at rest just off the road at the
  exit of La Source slows the pack; one hemmed in beside it waits a second.
- A streak of rain can miss its splash on the road: each quarter-metre cell keeps only the strongest.
- Only the followed car has two headlight shadow maps. The other cars have one beam and rough blockers. Spray in a reflection is lit as from the main view.
