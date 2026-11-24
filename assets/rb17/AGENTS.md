# Updating the RB17

This repository builds the isolated 2026 final-design RB17 study. The target for a future game integration is the plain-JavaScript model slot in Alpenglow. Render the studio and orbit views from the same four-wheel GLB.

Start every geometry revision at the earliest affected stage. Record dimension or variant changes in `model/package.py` before revising dependent parts. Use a new output directory for the revision so the previous model, its measurements and its camera views remain available for comparison.

1. Establish the package from the wheelbase and the nominal rim bead diameter. The current wheel and tyre pair is the 18-inch slick configuration. Keep the model in metres.
2. Work through full physical coachwork sections in `model/coachwork_master.py` and the shared cockpit fit in `model/cockpit_package.py`. Compare plan, side and three-quarter views with the sources in `model/README.md`. Check the main volume and silhouette before refining openings. Preserve the master NURBS surface and editable subdivision cages.
3. Revise aperture dies, overhangs and internal returns in `model/surfacing.py` and `model/sidepod.py`. Inspect the sidepod from above and alongside the car. Finish optical parts, fitments and materials after the supporting surfaces are established.
4. Rebuild the Blender master and four-wheel GLB. Check static tyre clearance, both the authored cages and subdivided surfaces for intersections, dimensions, float32 degeneracies and the full instanced export budget. Regenerate and test the Alpenglow package against the new GLB checksum.
5. Reimport the new GLB for the studio views and inspect the resulting images under the same camera rigs. Export the inspection cage from the updated Blender master. Refresh the preview, downloads and measurements together.

The commands and source references are in `model/README.md`.

Keep the AAA photographic likeness goal open while a visible mismatch remains in any reviewed angle. Preserve the real reference links and complete matched cameras when revising the viewer.

Use the publisher’s full-size files for judgement of the front lip, sidepod and other small silhouettes. The matched photographic frame records camera coordinates. For a close check use the plate dimensions in `model/cameras.json`, an off-axis crop or the full native render. Inspect smooth shading with outlines disabled. Measure a panel gap in the 3D model before altering its gauge from an image.

The native inspection renderer and the studio renderer must import the same released GLB. Keep 4K studio images, all source-sized surface renders, the orbit model, the original cage and the in-game adapter on the same revision.

Check revisions to the service bonnet against the structural nose box and the wiper plinth. Run `model/check_forebody.py` on the exported GLB before reviewing the finish. Keep the photographic camera survey independent of the NURBS control net.

Start this revision’s front package in `model/package.py` and `model/forebody_stations.py`. The preserved 3D tooling coordinates are installed on the revised NURBS mould before subdivision. Read the study README for the three registered forebody views.

The upper nose crown and rolled lower surface share the same transverse station. Inspect silhouette height and section thickness on both profile and front three-quarter films when changing `model/nose_section.py`. Recheck placement of the separate etched wordmark on the nose medallion.

For sidepod edits, run `model/check_sidepod.py` on the rebuilt editable master before inspecting the finish. Check the complete inner duct, both laminate returns and both clamshell interfaces. In the Site, the sidepod inspection centres come from `model/sidepod-focus.json`.

The front wheel opening is trimmed in installed spindle coordinates. Preserve the full transverse section from the NURBS crown into the rolled return when changing the body. Check both the splitter and paint for contact after altering the outboard chord, fence rake or wheel offset. Keep the complete mounted wing closed and check its two stays. Use `model/wheelhouse-focus.json` for the native-detail exposures.
