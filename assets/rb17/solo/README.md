# Red Bull RB17 r57 Blender archive

R57 is the historical standalone study. Its measurements and files below describe that revision. Continue current exterior work in the native JavaScript generator. [Current handoff](../../../HANDOFF.md) · [Native RB17](../../../src/world/cars/rb17.js)

[Archived GLB](model/rb17-r57.glb) · [Archived Blender assembly](model/rb17-r57.blend) · [R57 triangle counts](model/model-info.json)

| Model data | Value |
| --- | --- |
| Assembled triangles | 675,206 |
| Triangles in mesh definitions | 628,470 |
| Mesh instances | 203 |
| Maximum subdivision | Catmull–Clark level 2 |
| Requested assembled range and ceiling | 500,000–750,000 and 750,000 |
| Authoring coordinate system | Metres, X aft, Y right, Z up |
| Runtime coordinate system | glTF Y-up, nose along negative X |

## Body and reference dimensions

The front and rear wheel shoulders have continuous transverse sections tangent to their circular rolled openings. Each long crown slot is trimmed into its shoulder at the position derived from the overhead and side photographs. The forward sidepod shoulder shares vertices with the front fender. At the rear wheel the sidepod deck turns into the underwash wall on a common rounded section. A cubic section spans the carbon engine cover and its painted shoulder. The small openings are subtractive trims applied after subdivision. Their formed edges terminate inside the laminates. The parent control cages and the cutting profiles are editable. Each wheel crown has a long relief and five small openings beside the suspension bay. The roof scoop has a forward inlet and four openings on either side of its centre ridge. Two hooked through-openings flank the exhaust on the carbon deck. Each retains a tongue of the parent laminate. The studio side exposure shows six swept sidepod louvres per side and a separate upper slot. Four sidepod louvres are fully visible in the overhead exposure. [Front and rear openings, overhead original](https://www.topgear.com/sites/default/files/2025/12/005_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Rear oblique original](https://www.topgear.com/sites/default/files/2025/12/008_0.jpg)

The painted shoulder and lower rollover share one quad surface. The shoulder rises toward the rear wheel. Over the final 70 mm of the marked run, the lower edge rises from about 617 to 619 mm. The separate crown relief begins farther aft. The inner aperture and the lower blade have their own physical profiles. The four-sided outlet passes through the sloping wall, with circular corner fillets. The formed carbon liner follows the inner normal of the outer mould. [Native side comparison](preview/native/sidepod-rising-rail-side.png) · [Native quarter comparison](preview/native/sidepod-rising-rail-quarter.png) · [Front three-quarter original](https://www.topgear.com/sites/default/files/2025/12/003_0.jpg) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Sidepod geometry](sidepod-seats.json) · [Rear clamshell geometry](rear-press.json)

The fixed rear wing and both turned endplates share one cage. The adjustable centre flap has its own hinge clearance. At each side, the clamshell return and wing leave an opening crossed by a short tie. The lower transverse lamp has a red guide, a transmissive cover and a dark outer collar seated against the wing. The upper wing surfaces are exposed carbon. [Low rear original](https://www.topgear.com/sites/default/files/2025/12/006_0.jpg) · [High rear original](https://www.topgear.com/sites/default/files/2025/12/008_0.jpg) · [Direct rear original](https://www.topgear.com/sites/default/files/2025/12/009_0.jpg) · [Native near-endplate comparison](preview/native/rear-wing-near-endplate.png) · [Native far-endplate comparison](preview/native/rear-wing-far-endplate.png)

The model uses a nominal 3,185 mm wheelbase. The earlier package used 3,150 mm. The initial calibration tested 3,185 and 3,205 mm. Reanalysis of the parked blue car using the nominal 710 and 730 mm tyres gives a 3,032–3,314 mm envelope. All 24 lens and edge-reading trials admit both 3,150 and 3,185 mm. On the silver car the visible rim flange would need a mean diameter of about 504–506 mm for the shorter wheelbase or 510–512 mm for the longer one. The 18-inch designation measures the hidden bead seat. The wheel-opening radii in the model are 380 mm front and 390 mm rear. The local section radii, laminate thicknesses and concealed duct depths are photographic reconstructions. [Scale measurements](photo-scale.json) · [Clamshell sections](clamshell-die.json) · [Upper openings](upper-openings.json)

## Measured photo fit

At the nominal 3,185 mm wheelbase, the near rear-wing edges in low rear view 006 have RMS offsets of 2.3 and 1.6 mm. The far outer edge has a 6.7 mm RMS offset and an 11.9 mm maximum. The side, raised rear and direct rear views reach approximately 14 mm. Independent hardware landmarks and tyre-based scaling limit absolute dimensional certainty. Earlier photo measurements retain their original revision in the measurement record. [Per-feature measurements and native contour readings](photo-fit.json)

The rear fender carries a single shoulder into the wheel opening. The overhead half-breadths are within 3 mm at the measured stations from X 0.83 to 1.39 m. The leading corner still falls about 33 mm forward in the low rear projection, with an offset of 45 mm on the approach. Along the lower return the offset falls to 5 mm or less between native rows 3350 and 3600. The painted deck below the side windows uses a shared transverse section through the two panel joins. [Fender comparison](preview/native/rear-haunch-leading-transition.png) · [Overhead original](https://www.topgear.com/sites/default/files/2025/12/005_0.jpg) · [Low rear original](https://www.topgear.com/sites/default/files/2025/12/006_0.jpg)

The exported primary coachwork has one connected shell, six duplicate triangles and 169 edges incident to more than two faces. The open trim and panel boundaries are recorded separately. Those coachwork counts and the winding check date from the earlier revision. Across the 183 mesh definitions of this revision a check of the evaluated meshes found no loose vertices and no zero-area triangles. [Export measurements](photo-fit.json)

## Cockpit

The side glass ends ahead of the door's rear shutline on a long swept edge. The shutline is vertical in the side view from the beltline to the roof, and the carbon behind it belongs to the fixed coaming. A flush round fuel filler flap sits on the coaming behind each window, and a recessed teardrop handle straddles the shutline. These were placed on the greenhouse surface from the side photograph (the flap from the side and plan photographs together) and checked in the side, front three-quarter and plan views. [Feature coordinates](cockpit-features.json) · [Side original](https://www.topgear.com/sites/default/files/2025/12/004_0.jpg) · [Front three-quarter original](https://www.topgear.com/sites/default/files/2025/12/003_0.jpg)

## Rear fender and the low-rear camera

The crest of the fender's leading shoulder is a crisp line in the plan, side and front three-quarter photographs, and the model's crest rail lies on it. The cage carries one row of vertices on that rail; it now has a subdivision crease from the door to the crown slot, where the edge used to fade out near X = 0.8 m. Below the crest, aft of the door, the section is a near-vertical wall, a concave corner and a shelf out to the outer rail, in place of a rounded shoulder. Both rails are unchanged, so the plan and side outlines do not move. [Section](sidepod_press.py) · [Crease](sidepod_form.py)

The low-rear camera `rbat_rear_lq` is not reliable away from the rear of the car. The side and plan photographs locate the centre of the fuel filler flap to 5 mm, and the front three-quarter view agrees to about 10 mm; the low-rear camera places it about 45 mm away. `rbat_rear_lq_refit` is a provisional refit on the flap and the rear hub that holds the wing, arch top and rear tyre where they were; with it the door handle recess and the sidepod louvres fall into place. The 33 mm and 45 mm offsets quoted for the leading corner under Measured photo fit came from the earlier camera and overstate the error. The rim flanges measure 506 mm (front) and 514 mm (rear) in the side photograph and 500 mm in the model. [Camera refit](tools/refit_camera.py) · [Cameras](photo-cameras.json)

Outlines and dimensions are taken from the four orthogonal photographs (side, plan, front, rear). The three-quarter views are for judging form by eye.

## Open points

- **Leading face of the rear fender.** In the side photograph the face's outline is right to 1–2 cm: the crest, the crown slot, the swept leading edge and the foot all lie on the model's. Its form is not. On the car the face is one smooth surface from the crisp leading edge across to the wheel-arch lip. In the model it has a vertical crease near X = 1.10 m where two section formulas meet, a kink beside the arch, a bulbous corner where the leading edge meets the sidepod, and it is fuller than the car's, which is what reads as the shell standing proud in the low-rear view. The step under the crest corrects only the first 5 cm. The sections between the outer rail and the arch lip need re-authoring ([rear_form.py](rear_form.py), `wheelhouse_frame` in [sidepod_press.py](sidepod_press.py)).
- **Rear wheel opening.** The front upper arc of the opening sits about 2 cm inside the photographed one in the side view; the car's opening is not concentric with the wheel there.
- **Waviness.** Against a low-order B-spline fitted to the rear deck itself, 81% of the deck departs by 0.8 mm RMS; the rest departs by 3 mm or more in bands beside the suspension bay, the crown vent and the joins between section formulas. Moving the smooth interior toward that master made no measurable difference and is not in the build: the waviness that shows is in those bands, and removing it means re-authoring the sections there. [Waviness map tool](tools/waviness.py)
- **Suspension bays.** Their rims are part of the cage (27 rim edges at the rear) and read as soft curves where the car has near-straight sides and tight corners.
- **Oblique cameras.** Only the low-rear camera has been tested against independent control points.

## Checking a build

`tools/compare.py` renders a built car through the calibrated photo cameras as three panels per view: outlines on the native photo window, clay shading and zebra stripes. The form is judged on the clay and zebra panels first, and only then against the photograph. `tools/requirements.txt` lists what the tools need beyond the build. `fitting/`, `skin/`, `slabs/` and `lines/` hold contour traces and surface-fitting experiments; the build does not read them, apart from `cockpit-features.json`.

    .venv/bin/python tools/compare.py model/rb17-r57.blend build/check.png "rbat_plan:9200,5850,11500,6850:0.67" "rbat_rear_lq:2000,1900,5200,4600:0.3"

## Photographs

The index covers 60 publisher images. The manifest contains source pages, direct image URLs, native dimensions and SHA-256 hashes. The registered silver overhead is 15,000 pixels wide. Native PNG comparisons use one render pixel per original photograph pixel. [Original photo index](REFERENCES.md) · [Publisher manifest](reference-sources.json) · [Camera and crop coordinates](photo-cameras.json) · [Comparison sheets](preview/native)

## Build interface

The GLB contains the runtime geometry, materials and 13 images. Its use in a game requires a glTF 2.0 loader. The authoring environment is CPython 3.13 with bpy 5.3.0. Two separate scripts handle photographs. The procedural build takes its input from the local source files and the [editable cage library](package). [Dependency versions](requirements.txt)

A clean checkout uses CPython 3.13 with `venv` and `ensurepip` available. The build commands run from the repository root.

```sh
cd assets/rb17/solo
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build_car.py build/rb17.blend --glb build/rb17.glb --counts build/model-info.json
```

| Entry point | Output |
| --- | --- |
| `build_car.py build/rb17.blend --glb build/rb17.glb --counts build/model-info.json` | Editable assembly, game model and installed counts |
| `fetch_originals.py ./photo-library` | Original publisher files |
| `photograph.py model/rb17-r57.blend build/review front-fender-sidepod-plan --originals ./photo-library` | Native reference and render comparison |

