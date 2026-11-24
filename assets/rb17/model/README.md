# RB17 surface study

This is an independent photo reconstruction of the silver 2026 final-design Red Bull RB17. All lengths in the authoring scene are metres. The origin is on the ground at the axle midpoint, Blender X increases toward the tail, Y runs across the car and Z points up. The game adapter places its origin exactly on the ground at the axle midpoint.

The package follows a supplied wheelbase of 3.150 m. It uses the manufacturer's standard 18-inch slick configuration. The nominal 457.2 mm diameter is measured at the bead seats. The external rim lip and the tyre have larger diameters. Red Bull also lists 20-inch wheels with treaded tyres.

## Working files

Open the Blender master to edit the subdivision cages, spline trim, optical components, wheels, cockpit and aero assemblies. The hidden construction collection contains transverse section guides. The Rhino file holds the matching pair of untrimmed degree-three master surfaces. The JSON file preserves their full knot vectors and control nets. The final clamshell includes the aperture returns, cowl joint and tooling details defined in the procedural source.

The GLB is the complete PBR delivery, with all four wheels, texture maps and materials packed inside. The studio stills use a fresh import of that GLB. The eight studio images retain all 3,840 × 2,160 rendered pixels. In Compare photograph, Surface shows the geometry under neutral studio light at the original plate’s dimensions. Live materials renders the selected area from the GLB with its PBR materials. Dragging either pane moves the paired views together. The 100% setting maps a source pixel to a physical display pixel.

The grid button in Orbit 3D shows the unsubdivided clamshell and sidepod cages. The wireframe button displays the assembled car’s exported triangles.

## Order of revisions

1. Start with the variant and the package in `model/package.py`. Recheck the wheelbase, bead seats, axle heights, ground plane and track before editing the body.
2. Change the transverse former sections in `model/coachwork_master.py` and the shared cockpit attachment in `model/cockpit_package.py`. The master evaluates a degree-three NURBS in both directions. Inspect the side, front and plan views with plain paint and long strip lighting. Compare the four wheelhouse openings, cowl, rear shoulder and sidepod overhang from more than one camera. The front and rear wheelhouses must clear the measured tyre envelopes.
3. Edit the physical dies, duct returns, pod lips, canopy interface and aero attachments in `surfacing.py`, `sidepod.py`, `exterior_details.py` and `aero.py`. The control surface, aperture trims and lower skin have different jobs. Keep camera perspective in the viewer and camera rig.
4. Refine glass, gills, lamps, panel joints, running gear and material response after accepting the external volume. The packed tyre-mould and carbon-weave maps supply close-range detail.
5. Rebuild the GLB and master, validate the expanded four-wheel assembly, regenerate the native adapter, then render the updated GLB. A new mesh hash invalidates the previous adapter and renders. The renderer, viewer, native inspection, archive packager and release evidence check the delivered mesh identity.

When changing the rim choice, select the corresponding tyre carcass and tread. The 20-inch option needs its treaded tyre for an accurate depiction.

## Cameras and references

The former *Alpenglow · RB17 geometry review* supplied three construction revisions, assembly dimensions and photographic registrations. Its original camera crops and geometry were inspected read-only. The rebuilt clamshell and openings have physical three-dimensional design sections, shared tooling contours and real edge returns. The starboard and port NURBS construction surfaces, editable quad moulds and model are in metres.

The viewport and studio renderers read the same camera file, `model/cameras.json`. Each entry records position, view direction, camera up, focal length in pixels and optical centre on a 1600 × 900 reference frame. A resized viewport scales the photographic projection around that centre. Compare the silver final-design views first. Daylight running-car and factory angles corroborate the front opening, sidepod depth, wheel packaging and rear extraction paths. The running prototype has different equipment and livery.

The visual goal is a hyperrealistic AAA reconstruction with no identifiable discrepancies in matched views. Review the actual geometry under a second lighting arrangement as well. Calibration residuals and inferred concealed geometry limit what photography can establish. Rendered images, technical checks and dated review notes record the scope of each comparison.

The side and front three-quarter cameras use the outer rim flanges and the centres of the dished axle caps. Those features lie at different depths. The opposite mirrors in the side view supply another perspective check. Both extremities of the car give independent tests. The centre of the nose agrees closely in plan and falls short in the registered side photograph. The source archive includes the full-size measurements for both the side and three-quarter views in `verification/native-photo-review.json`.

## Rebuild

Use Blender 4.3 or newer. The per-pixel wheel map authoring uses NumPy and Pillow in Blender Python. The packed textures in the delivered files open directly. The studio-light radiance map can be regenerated with `python3 model/lighting_map.py dist/assets/studio-lights.hdr`. The external verification and native packing scripts use Python 3 and NumPy. The photographic edge check also uses SciPy and Pillow. The adapter check uses Node 20 or newer.

Run from the directory containing the `model` folder.

```sh
blender -b --python-exit-code 1 -P model/build.py -- --stage surface --output review
blender -b --python-exit-code 1 -P model/build.py -- --output output
python3 model/verify.py output/rb17.glb output/model-report.json
python3 model/pack_alpenglow.py output/rb17.glb output/rb17-alpenglow.js
node model/check_alpenglow.mjs output/rb17-alpenglow.js output/rb17.glb > output/abi.json
blender -b output/rb17-master.blend --python-exit-code 1 -P web/export-cage.py -- output/rb17.glb output/coachwork-cage.glb
```

The surface review retains the structural openings and leaves the optical assembly and small fittings for the finish pass. Both builds check the evaluated body against the four tyre meshes. The final build also checks the top clamshell and the individual aero mouldings for self-intersections in their editable cages and evaluated surfaces. The front mainplane and its integral wheel fences must have zero free edges. The upper and lower front wishbones must clear the wheelhouse returns, and each fence stay must engage both mounting surfaces. The final verifier expands every mesh instance and counts material, normal and UV seams. Its limits are 500,000 triangles and 250,000 uploaded position records.

To regenerate the untrimmed Rhino master, run the following command with the Python package `rhino3dm` installed.

```sh
python3 model/master_surface.py output/rb17-master-net.json output/rb17-master.3dm
```

The camera metadata records the original pixel dimensions independently for every photograph. For the eight review cameras they range from 7,680 × 4,320 to 15,000 × 8,438. A native surface render uses the delivered mesh and an off-axis camera for each tile. It uses broad neutral studio lighting and omits outline and cavity effects. The full material inspector draws fresh PBR geometry into the visible source-sized crop whenever the camera window moves.

Each comparison also has a saved 1,024 × 640 colour detail at the original photograph’s pixel scale. Cycles traces the full four-wheel GLB with its materials, including a 24-pixel margin for denoising. Select **Traced detail** to compare the rendered PNG with exactly the same region of the original photo. This view works without WebGL. The source package records the pixel rectangle for each camera in `material-details/regions.json`.

To verify those lenses independently, render a small border on each camera's full-size film. Compare its linear albedo and view-space normals with the saved close-up before colour development.

```sh
blender -b --python-exit-code 1 -P model/check_material_details.py -- render output/rb17.glb output/colour-checks front detail hero profile top rear rearRight tail
python3 model/check_material_details.py compare output/detail-films output/colour-checks output/native-colour-registration.json
```

To repeat the nose check, save the original Top Gear plates as `studio-003.jpg`, `studio-004.jpg` and `studio-005.jpg` in a local reference directory. The comparison measures the unmarked native files. It records their hashes, the camera hash, and the range across four edge thresholds.

```sh
blender -b --python-exit-code 1 -P model/native_inspection.py -- output/rb17.glb output/inspection front hero profile rear rearRight top detail tail
blender -b --python-exit-code 1 -P model/check_inspection.py -- output/rb17.glb output/inspection output/native-raster-check.json
python3 model/check_photographs.py output references
blender -b --python-exit-code 1 -P model/gallery.py -- output/rb17.glb output/exr front hero profile rear rearRight top detail tail
blender -b --python-exit-code 1 -P model/material_details.py -- output/rb17.glb output/detail-films front hero profile rear rearRight top detail tail
```

For the photographic views, `model/gallery.py` reimports the GLB and renders multilayer Cycles EXRs with albedo and normal passes. `model/develop_gallery.py` uses OpenEXR, NumPy, Pillow, Intel Open Image Denoise and Blender's AgX view transform. Give each revision its own output directory to keep the last accepted model and images available for comparison.

For a long render, add `--tiles` and give the gallery renderer a tile directory. Each completed crop is saved separately. Rerunning the command reuses crops with matching geometry, camera, studio lighting and sampling settings. Assemble the complete film before running the denoiser. The assembler accepts the tile directory printed for that camera.

```sh
blender -b --python-exit-code 1 -P model/gallery.py -- output/rb17.glb output/tiles hero --tiles
python3 model/join_gallery_tiles.py output/rb17.glb output/tiles hero output/exr/hero.exr
```

Develop each EXR at full resolution, then assemble the source archive. The recorded hashes connect the geometry, cameras, lighting, EXRs, developed images and native surface checks.

```sh
for view in front hero profile rear rearRight top detail tail; do
  python3 model/develop_gallery.py "output/exr/$view.exr" output/cameras --oidn /path/to/oidnDenoise
  python3 model/develop_gallery.py "output/detail-films/$view.exr" output/material-details --native-detail --oidn /path/to/oidnDenoise
done
python3 model/package_source.py output output/rb17-source.zip
```

## Removable bonnet and rear camera survey

The bonnet follows the bicubic parent mould. A four-sided quad patch spans its rounded front, longitudinal shoulders and cockpit installation flange. Both painted edges turn down into a recessed elastomer joint. The structural nose-box sections fit below the silver skin and the wiper plinth. The plan inspector opens on this junction at the original photographic scale.

Run `npm ci` before the Blender export. The glTF-Transform packing step reindexes untextured, isotropic materials and checks the retained triangle-corner attributes bit for bit. The Blender master retains its editable UVs and complete construction cages.

```sh
blender -b --python-exit-code 1 -P model/check_forebody.py -- output/rb17.glb output/bonnet-clearance.json
```

The two rear-quarter cameras use the full-size studio plates 006 and 007. The camera survey uses both wheel faces, the separate outer flange visible in 006, and the paired rear lamp ends. The outer and inner lamp endpoints are also checked in separate held-out fits. The source package records the native measurements, camera parameters and residuals in `verification/rear-pose-survey.json`.

## Alpenglow handoff

The public artifact identified itself as **Alpenglow**, revision `1795413046-5420`. It serves one HTML file with an internal JavaScript module registry and a custom WebGPU renderer.

For a future integration, embed the supplied `rb17-alpenglow.js` as a classic script before the game's main bundle. Immediately before the original `getCarModel()` call in async startup, install the decoded model.

```js
await globalThis.RB17Alpenglow.install(__m["world/carslot.js"]);
```

In `Game.start()`, add the geometry package to the options passed to the existing race constructor.

```js
car: globalThis.RB17Alpenglow.physics
```

This gives the simulation the matching wheelbase, tracks and wheel radius. Review any other race-option overrides when integrating into a later game revision. The adapter includes its source GLB hash, dimensions, material zones, lamp and camera anchors, and the active-aero hinges.

Alpenglow uses one canonical rotating wheel for all four corners and maps nine material zones to its own shaders. Its glass is opaque. The native asset uses the front-right wheel geometry. The GLB preserves the wider rear tyres and the full glass, paint and composite materials. The local integration check exercises the published car-slot contract, mesh builder, suspension hardpoints and reflection geometry. Live gameplay performance requires a separate in-game test.

## Reference material

- [Top Gear final-design studio photographs](https://www.topgear.com/car-news/first-look/final-design-red-bulls-wild-rb17-hypercar). Plates 1 and 2 establish the brow and front opening, 3 and 4 the side elevation, 5 the plan, 6 through 9 the rear assembly, 10 through 13 the lighting and duct details, and 14 through 16 the cockpit.
- [Top Gear factory visit](https://www.topgear.com/car-news/big-reads/rbatcave-secrets-behind-red-bulls-mind-blowing-rb17-hypercar). The workshop images establish the cockpit and exhaust context.
- A 403 mm front three-quarter photograph supplies a long-lens daylight view of the nose, rims and front wing. The running prototype carries different trim from the silver final-design car. [Goodwood photograph](https://www.goodwood.com/globalassets/.road--racing/event-coverage/fos/2026/07-july/rb17-feature/rb17-interview-fos-26-1.jpg) · [Goodwood interview with Adrian Newey](https://www.goodwood.com/grr/event-coverage/festival-of-speed/interview-adrian-newey-reveals-all-after-his-first-drive-in-the-rb17-at-goodwood/)
- [RACER Goodwood track photographs](https://racer.com/2026/07/15/red-bull-rb17-makes-public-track-debut-at-goodwood). The running prototype supplies a second lighting environment and independent camera positions.
- The outdoor sidepod close-up resolves the carbon surfaces inside the pressed openings, the separate upper vent and the sill edge below them. The paddock series also shows the front wheel and the diffuser from ground level. [Le Volant photograph](https://levolant.jp/wp-content/uploads/2026/07/RB17_09_LV_260728_Goodwood_FoS.jpg) · [Goodwood report](https://levolant.jp/2026/07/30/447067/?more=0)
- [Red Bull Advanced Technologies technical specifications](https://www.redbulladvancedtechnologies.com/projects/rb17). See the Wheels, Tyres and Brakes sections.

- The rolling prototype provides a separate head-on daylight comparison and both rear quarters. [Top Gear testing gallery](https://www.topgear.com/car-news/adrian-newey-and-others-will-drive-v10-rb17-goodwood-first-time)

The body sections, concealed duct depths and cabin packaging are reconstructed from photographs.
