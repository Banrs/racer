# Red Bull RB17, 2026 front wheelhouse

This study contains the four-wheel silver final-design RB17 in metres. The front and rear spindles are 3.150 m apart. The wheel tooling uses the 457.2 mm nominal bead seat of the 18-inch Michelin slick configuration.

Build the parent cubic coachwork before its wheel opening. `model/front_wheelhouse.py` forms the front cheek in installed coordinates and cuts the rolled arch relative to the front spindle. `model/aero.py` constructs each carbon wheel fence from the upper laminate of the front mainplane. The root, crest and back return share one quad cage. The outer fence and its stay use a common mounting datum. `model/build.py` checks the finished mainplane against the painted cheek and all four tyres, and checks that each stay reaches both mounting sockets.

The carbon wheel-bay liners in `model/wheel_tub.py` use cubic meridians swept around each spindle. The recessed crown covers the tyre shoulder and the inboard wall clears the suspension. A 2 mm return closes the laminate. The assembled mesh is checked for intersections with the clamshell and running gear.

The rear sidepod housing follows the updated transverse parent sections. The returned edges of the louvres meet their endwalls tangentially. Both sides share the same editable construction.

## Rebuild

Use Blender 4.3, Node 22 or later and Python with NumPy, Pillow and rhino3dm. Development of the Cycles image files also uses OpenEXR and Open Image Denoise.

```sh
npm ci
blender -b --python-exit-code 1 -P model/build.py -- --output output
python model/verify.py output/rb17.glb output/model-report.json
blender -b output/rb17-master.blend --python-exit-code 1 -P model/check_front_fence.py -- output/installed-fence-clearance.json
blender -b output/rb17-master.blend --python-exit-code 1 -P model/export_wheel_trims.py -- output/wheelhouse-trim.json
python model/measure_front_arch.py output/wheelhouse-trim.json references/studio-004.jpg output/front-arch-elevation.json
blender -b output/rb17-master.blend --python-exit-code 1 -P model/check_sidepod.py -- output/sidepod-audit.json
blender -b --python-exit-code 1 -P model/check_forebody.py -- output/rb17.glb output/bonnet-clearance.json
python model/master_surface.py output/rb17-master-net.json output/rb17-master.3dm
python model/pack_alpenglow.py output/rb17.glb output/rb17-alpenglow.js
node model/check_alpenglow.mjs output/rb17-alpenglow.js output/rb17.glb
blender -b --python-exit-code 1 -P model/native_inspection.py -- output/rb17.glb output/inspection hero profile top detail
blender -b --python-exit-code 1 -P model/material_details.py -- output/rb17.glb output/colour hero profile top detail --focus model/wheelhouse-focus.json
blender -b --python-exit-code 1 -P model/gallery.py -- output/rb17.glb output/studio hero profile top detail --tiles
```

The shaded model and neutral surface frames both use the full photographic image dimensions. `web/render-shaded-plates.py` renders the entire image with the orbit viewer’s materials and studio HDR and checks the joins against independently positioned crops. The original-pixel comparisons open with the shaded model. The colour details use 64-sample Cycles exposures at the matching native film scale. Each overview uses a separate 4K exposure of the same exported model. The references and adapter contract are documented in `model/README.md`.

## Full-frame inspection

The private Site's photographic inspector offers ten views of the same GLB. Choose 100% for one original pixel per physical display pixel, or 3D orbit for a free camera. The side profile opens on the front wheel. The front and elevated-front cameras use the separate floor-contact and headlamp resection in the construction archive. The close camera uses the rear edge of the front wheel flange and the door hardware. Camera uncertainties remain visible in comparisons.

The camera survey and inspector source are in `web/inspection/`. Build its renderer with `node web/bundle-inspection.mjs web/inspection/camera-survey.json dist/wheelhouse/review/native-orbit.js`. The frame manifest identifies each original photograph by its SHA-256 hash and dimensions.
